open! Base
open Stdlib.Bigarray
open Openxla

let host n =
  let a = Genarray.create float32 c_layout [| n |] in
  Genarray.fill a 2.;
  a
;;

let upload client : Buffer.t @ unique = Buffer.of_bigarray client (host 4)

let check (b @ local) ~donor expected =
  [%test_eq: int option] (Buffer.donated_parameter b) donor;
  let a = array1_of_genarray (Buffer.to_bigarray b ~kind:float32) in
  for i = 0 to Array1.dim a - 1 do
    assert (Float.(a.{i} = expected))
  done
;;

let one (outputs @ unique) ~donor expected =
  match outputs with
  | [ y ] -> Buffer.with_release y (fun b -> check b ~donor expected [@nontail])
  | _ -> failwith "Expected one output"
;;

let reject (f @ local once) =
  match f () with
  | exception (Invalid_argument _ | Error _) -> ()
  | _ -> failwith "Expected an invalid alias or input"
;;

let alias parameter output : Computation.alias = { parameter; output }

let negate client n =
  let builder = Builder.create "negate" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [| n |]) in
  let c = Computation.build ~aliases:[ alias 0 0 ] (Op.neg x) in
  Executable.compile client c
;;

let validation client =
  let builder = Builder.create "validate_aliases" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [| 4 |]) in
  let y = Op.parameter builder ~index:1 (Shape.create F32 [| 4 |]) in
  let z = Op.add x y in
  let invalid aliases = reject (fun () -> Computation.tuple ~aliases [| z; x |]) in
  invalid [ alias 0 0; alias 0 1 ];
  invalid [ alias 0 0; alias 1 0 ];
  invalid [ alias (-1) 0 ];
  invalid [ alias 0 2 ];
  invalid [ alias Int.max_value 1 ];
  reject (fun () -> Computation.build ~aliases:[ alias 0 0 ] (Op.reshape x [| 2; 2 |]));
  reject (fun () -> Computation.build ~aliases:[ alias 1 0 ] (Op.lt x y));
  (* A failed validation must leave the builder usable. *)
  let e = Executable.compile client (Computation.build ~aliases:[ alias 0 0 ] z) in
  Buffer.with_release (upload client) (fun y ->
    one
      (Executable.run_donating e [ Donate (upload client); Borrow y ])
      ~donor:(Some 0)
      4.;
    check y ~donor:None 2.;
    (* Distinct handles can point at the same allocation. *)
    one (Executable.run_donating e [ Donate (Buffer.retain y); Borrow y ]) ~donor:None 4.;
    check y ~donor:None 2.;
    reject (fun () -> Executable.run_donating e [ Donate (Buffer.retain y) ] [@nontail]);
    assert (Buffer.reference_count y = 1);
    reject (fun () ->
      let wrong = Buffer.of_bigarray client (host 3) in
      Executable.run_donating e [ Donate (Buffer.retain y); Donate wrong ] [@nontail]);
    assert (Buffer.reference_count y = 1));
  let input = upload client in
  let other = Buffer.retain (borrow_ input) in
  one (Executable.run_donating e [ Donate input; Donate other ]) ~donor:None 4.;
  let result =
    Executable.run_map
      ~donate_inputs:true
      e
      ~inputs:(fun s -> exclave_
        let x = Buffer.of_bigarray_in s client (host 4) in
        [: x; x :])
      ~f:(fun _ b -> check b ~donor:None 4. [@nontail])
  in
  [%test_eq: unit iarray] result [: () :]
;;

let tuple client =
  let b = Builder.create "donate_tuple" in
  let param index = Op.parameter b ~index (Shape.create F32 [| 4 |]) in
  let x = param 0
  and y = param 1 in
  let roots = stack_ [: Op.add y y; Op.neg x :] in
  reject (fun () -> Computation.tuple_iarray ~aliases:[: alias 0 2 :] roots [@nontail]);
  let computation =
    Computation.tuple_iarray ~aliases:(stack_ [: alias 1 0; alias 0 1 :]) roots
  in
  let e = Executable.compile client computation in
  match Executable.run_donating e [ Donate (upload client); Donate (upload client) ] with
  | [ a; b ] ->
    Buffer.with_release a (fun a -> check a ~donor:(Some 1) 4. [@nontail]);
    Buffer.with_release b (fun b -> check b ~donor:(Some 0) (-2.) [@nontail])
  | _ -> failwith "Expected two outputs"
;;

let scoped client e =
  let inputs (s @ local) = exclave_
    let x = Buffer.of_bigarray_in s client (host 4) in
    [: x :]
  in
  let inspect _ (b @ local) = Buffer.donated_parameter b in
  [%test_eq: int option iarray] (Executable.run_map e ~inputs ~f:inspect) [: None :];
  [%test_eq: int option iarray]
    (Executable.run_map ~donate_inputs:true e ~inputs ~f:inspect)
    [: Some 0 :];
  Buffer.with_scope (fun outer ->
    let x = Buffer.of_bigarray_in outer client (host 4) in
    let result =
      Executable.run_map
        ~donate_inputs:true
        e
        ~inputs:(fun _ -> exclave_ [: x :])
        ~f:inspect
    in
    [%test_eq: int option iarray] result [: None :];
    check x ~donor:None 2. [@nontail])
;;

let asynchronous client =
  let e = negate client 4 in
  let submit (argument @ local unique) : Buffer.t @ unique =
    match Executable.run_donating_async e [ argument ] with
    | [ output ] -> output
    | _ -> failwith "Expected one output"
  in
  (* Drop the input owner immediately, then donate each pending result to the next
     dispatch. The only explicit wait is on a retained final handle. *)
  let input = upload client in
  let first =
    let x = borrow_ input in
    submit (Borrow x) [@nontail]
  in
  Buffer.release input;
  let rec chain n (b @ unique) : Buffer.t @ unique =
    if n = 0 then b else chain (n - 1) (submit (Donate b))
  in
  let last = chain 65 first in
  let retained = Buffer.retain (borrow_ last) in
  Buffer.release last;
  Buffer.with_release retained (fun b ->
    Buffer.await_ready b;
    Buffer.await_ready b;
    check b ~donor:(Some 0) 2. [@nontail]);
  (* Copies and ordinary blocking calls also synchronize without an explicit wait. *)
  let y = submit (Donate (upload client)) in
  let z = submit (Donate (Buffer.retain (borrow_ y))) in
  Buffer.with_release z (fun b -> check b ~donor:None 2. [@nontail]);
  one (Executable.run_donating e [ Donate y ]) ~donor:(Some 0) 2.;
  Buffer.with_release (upload client) (fun b ->
    reject (fun () ->
      Executable.run_donating_async e [ Donate (Buffer.retain b); Borrow b ] [@nontail]);
    assert (Buffer.reference_count b = 1));
  Buffer.release (submit (Donate (upload client)))
;;

let memory client =
  let n = 4 * 1024 * 1024 in
  let e = negate client n in
  let data = host n in
  Stdlib.Gc.full_major ();
  let input = Buffer.of_bigarray client data in
  let retained = Buffer.retain (borrow_ input) in
  let protected = Executable.run_donating e [ Donate retained ] in
  let two = Client.bytes_in_use client in
  one protected ~donor:None (-2.);
  check (borrow_ input) ~donor:None 2.;
  let reused = Executable.run_donating e [ Donate input ] in
  let single = Client.bytes_in_use client in
  one reused ~donor:(Some 0) (-2.);
  assert (Float.(Genarray.get data [| 0 |] = 2.));
  match two, single with
  | Some protected, Some donated ->
    Stdlib.print_endline
      [%string
        "Live bytes with retained input=%{protected#Int64}, donated \
         input=%{donated#Int64}"];
    let buffer_bytes = Int64.of_int (4 * n) in
    assert (Int64.(protected - donated >= buffer_bytes))
  | _ -> ()
;;

let run client =
  validation client;
  tuple client;
  asynchronous client;
  let e = negate client 4 in
  scoped client e;
  Buffer.with_release (upload client) (fun x ->
    one (Executable.run_owned e (stack_ [: x :])) ~donor:None (-2.);
    check x ~donor:None 2. [@nontail]);
  let b = Builder.create "no_alias" in
  let x = Op.parameter b ~index:0 (Shape.create F32 [| 4 |]) in
  let plain = Executable.compile client (Computation.build (Op.neg x)) in
  one (Executable.run_donating plain [ Donate (upload client) ]) ~donor:None (-2.);
  memory client
;;
