open! Base
open Stdlib.Bigarray
open Openxla

let input client x =
  Array1.of_array float32 c_layout [| x; -.x |]
  |> genarray_of_array1
  |> Buffer.of_bigarray client
;;

let check (buffer @ local) x =
  let actual = array1_of_genarray (Buffer.to_bigarray buffer ~kind:float32) in
  assert (Array1.dim actual = 2);
  assert (Float.(actual.{0} = x && actual.{1} = -.x))
;;

let run client =
  let builder = Builder.create "shared_executable" in
  let param index = Op.parameter builder ~index (Shape.create F32 [| 2 |]) in
  let computation =
    Computation.build
      ~aliases:[ { parameter = 0; output = 0 } ]
      (Op.add (param 0) (param 1))
  in
  let executable = Executable.compile client computation in
  let shared = input client 3. in
  let worker_handle = Buffer.retain (borrow_ shared) in
  let exercise side (handle @ local) =
    (* Both domains can read the shape and request the first host copy of the same buffer
       before either has used it in a computation. *)
    check handle 3.;
    assert (String.length (Computation.to_hlo_text computation) > 0);
    for i = 0 to 15 do
      let x = Int.to_float (i + (32 * side)) in
      (* Concurrent attempts to donate independently retained handles must preserve the
         original input for both domains. *)
      Buffer.with_release (input client x) (fun arg ->
        let outputs =
          Executable.run_donating executable [ Donate (Buffer.retain handle); Borrow arg ]
        in
        match outputs with
        | [ result ] ->
          Buffer.with_release result (fun y ->
            assert (Option.is_none (Buffer.donated_parameter y));
            check y (3. +. x) [@nontail])
        | _ -> failwith "Expected one output")
    done
  in
  (* This standalone test needs exactly one other domain. *)
  let worker =
    (Stdlib.Domain.Safe.spawn [@alert "-do_not_spawn_domains"]) (fun () ->
      Buffer.with_release worker_handle (exercise 1))
  in
  Buffer.with_release shared (fun b ->
    Exn.protect
      ~f:(fun () -> exercise 0 b [@nontail])
      ~finally:(fun () -> Stdlib.Domain.join worker);
    assert (Buffer.reference_count b = 1);
    check b 3. [@nontail])
;;
