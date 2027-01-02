open! Base
open Stdlib.Bigarray
open Openxla

let host () = genarray_of_array1 (Array1.of_array float32 c_layout [| 1.; 2.; 3. |])

let check (b @ local) =
  let a = array1_of_genarray (Buffer.to_bigarray b ~kind:float32) in
  assert (Float.(a.{0} = 1. && a.{1} = 2. && a.{2} = 3.))
;;

let expect_exit (f @ local once) =
  match f () with
  | exception Stdlib.Exit -> ()
  | _ -> failwith "Expected callback to raise Stdlib.Exit"
;;

let program client n =
  let b = Builder.create "owned_results" in
  let x = Op.parameter b ~index:0 (Shape.create_iarray F32 [: n :]) in
  Executable.compile client (Computation.tuple [| x; Op.neg x |])
;;

let[@inline never] orphaned_owner (b @ local) =
  let ignored = Buffer.retain b in
  assert (Buffer.reference_count ignored = 2)
;;

let scopes client e (retained @ local) =
  check retained;
  orphaned_owner retained;
  Stdlib.Gc.compact ();
  assert (Buffer.reference_count retained = 1);
  Buffer.with_release (Buffer.retain retained) (fun b ->
    assert (Buffer.reference_count b = 2);
    check b [@nontail]);
  assert (Buffer.reference_count retained = 1);
  (match Buffer.with_release (Buffer.retain retained) (fun _ -> raise Stdlib.Exit) with
   | exception Stdlib.Exit -> ()
   | _ -> failwith "with_release swallowed an exception");
  assert (Buffer.reference_count retained = 1);
  (* A reference held by the caller makes scope cleanup observable without GC. *)
  Buffer.with_scope (fun outer ->
    let a = Buffer.retain_in outer retained in
    assert (Buffer.reference_count retained = 2);
    (match
       Buffer.with_scope (fun inner ->
         let temp = Buffer.retain_in inner a in
         assert (Buffer.reference_count temp = 3);
         check temp;
         raise Stdlib.Exit)
     with
     | exception Stdlib.Exit -> ()
     | _ -> failwith "Scope swallowed a callback exception");
    assert (Buffer.reference_count retained = 2);
    check a [@nontail]);
  assert (Buffer.reference_count retained = 1);
  let escaped =
    Buffer.with_scope_unique (fun scope ->
      let x = Buffer.of_bigarray_in scope client (host ()) in
      Buffer.await_ready x;
      Buffer.await_ready x;
      assert (Buffer.reference_count x = 1);
      let ys = Executable.run_in scope e (stack_ [: x :]) in
      let first = ys.:(0) in
      let second = ys.:(1) in
      let a = array1_of_genarray (Buffer.to_bigarray second ~kind:float32) in
      assert (Float.(a.{1} = -2.));
      check first;
      Buffer.retain first [@nontail])
  in
  assert (Buffer.reference_count (borrow_ escaped) = 1);
  Stdlib.Gc.compact ();
  Buffer.await_ready (borrow_ escaped);
  check (borrow_ escaped);
  let results =
    let x = borrow_ escaped in
    Executable.run_owned e (stack_ [: x :]) [@nontail]
  in
  Buffer.release escaped;
  (match results with
   | [ first; second ] ->
     check (borrow_ first);
     Buffer.release first;
     Buffer.with_release second (fun y ->
       assert (Float.((array1_of_genarray (Buffer.to_bigarray y ~kind:float32)).{1} = -2.)))
   | _ -> failwith "Expected two owners");
  let bits = genarray_of_array1 (Array1.of_array int16_unsigned c_layout [| 0x3f80 |]) in
  Buffer.with_release (Buffer.of_bf16_bits client bits) (fun b ->
    assert ((array1_of_genarray (Buffer.to_bf16_bits b)).{0} = 0x3f80));
  Buffer.with_scope (fun scope ->
    let b = Buffer.of_bf16_bits_in scope client bits in
    assert ((array1_of_genarray (Buffer.to_bf16_bits b)).{0} = 0x3f80))
;;

let mapped e (input @ local) =
  let inputs (scope @ local) = exclave_
    let x = Buffer.retain_in scope input in
    assert (Buffer.reference_count input = 2);
    [: x :]
  in
  let previous = ref None in
  let check_released () =
    assert (Buffer.reference_count input = 1);
    Option.iter !previous ~f:(fun b -> assert (Buffer.reference_count b = 1))
  in
  let f i (b @ local) =
    check_released ();
    previous := Some (Buffer.retain b);
    assert (Buffer.reference_count b = 2);
    let a = array1_of_genarray (Buffer.to_bigarray b ~kind:float32) in
    assert (Float.( = ) a.{1} (if i = 0 then 2. else -2.));
    i
  in
  [%test_eq: int iarray] (Executable.run_map e ~inputs ~f) [: 0; 1 :];
  check_released ();
  expect_exit (fun () ->
    Executable.run_map e ~inputs ~f:(fun i b ->
      ignore (f i b);
      raise Stdlib.Exit)
    [@nontail]);
  check_released ();
  expect_exit (fun () ->
    Executable.run_map
      e
      ~inputs:(fun scope ->
        let _ = inputs scope in
        raise Stdlib.Exit)
      ~f [@nontail]);
  check_released () [@nontail]
;;

let dependent_memory_pacing client =
  let size = 4 * 1024 * 1024 in
  let host = Genarray.create float32 c_layout [| size |] in
  Genarray.fill host 1.;
  let e =
    let b = Builder.create "declined_donor" in
    let x = Op.parameter b ~index:0 (Shape.create_iarray F32 [: size :]) in
    Executable.compile client (Computation.build x)
  in
  Stdlib.Gc.full_major ();
  let before = Stdlib.Gc.quick_stat () in
  for _ = 1 to 16 do
    let b = Buffer.of_bigarray client host in
    Buffer.release b
  done;
  for _ = 1 to 16 do
    let donor = Buffer.of_bigarray client host in
    match Executable.run_donating e [ Donate donor ] with
    | [ out ] -> Buffer.release out
    | _ -> failwith "Expected one output"
  done;
  let after_released = Stdlib.Gc.quick_stat () in
  [%test_eq: int] after_released.major_collections before.major_collections;
  (* Unreleased buffers must still drive collection so abandoned storage is reclaimed. *)
  let last = ref None in
  for _ = 1 to 16 do
    last := Some (Buffer.of_bigarray client host)
  done;
  let after_dropped = Stdlib.Gc.quick_stat () in
  assert (after_dropped.minor_collections > after_released.minor_collections);
  last := None;
  Stdlib.Gc.full_major ()
;;

let run client =
  let e = program client 3 in
  let b = Buffer.of_bigarray client (host ()) in
  let retained = Buffer.retain (borrow_ b) in
  assert (Buffer.reference_count (borrow_ b) = 2);
  Buffer.release b;
  assert (Buffer.reference_count (borrow_ retained) = 1);
  scopes client e (borrow_ retained);
  Buffer.release retained;
  Buffer.with_release (Buffer.of_bigarray client (host ())) (mapped e);
  dependent_memory_pacing client
;;

let device_memory client =
  (* Fence the upload with a read. Check allocator usage without forcing a GC between
     ownership transitions. *)
  let bytes () = Option.value_exn (Client.bytes_in_use client) in
  (* The callback can publish the result before it drops its final PJRT reference. Poll
     the allocator only if that cleanup is still visible. No collection or extra device
     work should be necessary to release the allocation. *)
  let after_release ~at_most =
    let rec check remaining =
      let live = bytes () in
      if Int64.(live <= at_most)
      then live
      else if remaining = 0
      then
        raise_s [%message "PJRT retained device memory" (at_most : int64) (live : int64)]
      else (
        Thread.delay 0.001;
        check (remaining - 1))
    in
    check 100
  in
  match Client.bytes_in_use client with
  | None -> Stdlib.print_endline "PJRT allocator statistics unavailable"
  | Some _ ->
    let size = 4 * 1024 * 1024 in
    let host = Genarray.create float32 c_layout [| size |] in
    Genarray.fill host 1.;
    Stdlib.Gc.full_major ();
    let before = bytes () in
    let b = Buffer.of_bigarray client host in
    ignore (Buffer.to_bigarray (borrow_ b) ~kind:float32);
    let live = bytes () in
    let hold = Buffer.retain (borrow_ b) in
    Buffer.release b;
    let retained = bytes () in
    Buffer.release hold;
    let expected = Int64.of_int (size * 4) in
    let after = after_release ~at_most:Int64.(retained - expected) in
    Stdlib.print_endline
      [%string
        "PJRT bytes before=%{before#Int64} live=%{live#Int64} retained=%{retained#Int64} \
         released=%{after#Int64}"];
    assert (Int64.(live - before >= expected));
    assert (Int64.(retained - after >= expected));
    for i = 1 to 8 do
      (match
         Buffer.with_scope (fun scope ->
           let input = Buffer.of_bigarray_in scope client host in
           ignore (Buffer.to_bigarray input ~kind:float32);
           assert (Int64.(bytes () - after >= expected));
           if i % 2 = 0 then raise Stdlib.Exit)
       with
       | () -> assert (i % 2 = 1)
       | exception Stdlib.Exit -> assert (i % 2 = 0));
      [%test_eq: int64] (after_release ~at_most:after) after
    done;
    let e = program client size in
    let inputs (scope @ local) = exclave_
      let input = Buffer.of_bigarray_in scope client host in
      [: input :]
    in
    let baseline = bytes () in
    (* The first callback raises, leaving another output still to release. *)
    expect_exit (fun () -> Executable.run_map e ~inputs ~f:(fun _ _ -> raise Stdlib.Exit));
    [%test_eq: int64] (after_release ~at_most:baseline) baseline;
    ignore (Executable.run_map e ~inputs ~f:(fun _ b -> Buffer.shape b));
    [%test_eq: int64] (after_release ~at_most:baseline) baseline
;;
