open! Core
open! Fox_core
module Transfers = Fox_jit.Transfers

let bytes client =
  match Openxla.Client.bytes_in_use client with
  | Some bytes -> Int64.to_int_exn bytes
  | None -> failwith "The CUDA allocator did not report live memory"
;;

(* A download can signal completion while a PJRT callback still owns the source. Only wait
   at teardown. The live-buffer checks in the training loop stay immediate. *)
let check_released client ~before =
  let rec loop ~remaining =
    let live = bytes client in
    if live <> before
    then (
      if remaining = 0
      then
        raise_s
          [%message "CUDA buffers still live after teardown" (before : int) (live : int)];
      ignore (Core_unix.nanosleep 0.001 : float);
      loop ~remaining:(remaining - 1))
  in
  loop ~remaining:1000
;;

let default_results client ~before =
  let transfers = Transfers.create () in
  (* Each result occupies 1 MiB. The cumulative output exceeds the CUDA pool. Keep a few
     intermediate values alive and drop the rest like an ordinary training loop, without
     donation, explicit releases or manual collection by the caller. *)
  let steps = 8192 in
  let elements = 128 * 1024 in
  let put x =
    Tensor.Typed.create Float ~dims:[: elements :] x
    |> Value.of_typed_tensor
    |> Fox_jit.device_put ~client ~transfers
  in
  let delta = put 1. in
  let step = Staged.unstage (Fox_jit.jit' ~client ~transfers ~f:(Value.add delta) ()) in
  let state = ref (put 0.) in
  let saved = ref [] in
  let peak = ref (bytes client) in
  for i = 1 to steps do
    state := step !state;
    assert (Fox_jit.is_device !state);
    if i = 1 || i = steps / 2 || i = steps then saved := (i, !state) :: !saved;
    peak := Int.max !peak (bytes client)
  done;
  let live = bytes client in
  let total = steps * elements * 8 in
  print_s
    [%message
      "CUDA default results"
        (steps : int)
        (total : int)
        ~peak:(!peak : int)
        (live : int)
        (transfers : Transfers.t)];
  [%test_eq: int] (Transfers.uploads transfers) 2;
  [%test_eq: int] (Transfers.downloads transfers) 0;
  [%test_eq: int] (Transfers.donations transfers) 0;
  (* Allow room for saved tensors and unreachable buffers awaiting collection. *)
  if !peak - before >= 256 * 1024 * 1024
  then
    raise_s [%message "Excessive CUDA memory growth" (before : int) ~peak:(!peak : int)];
  List.iter !saved ~f:(fun (i, value) ->
    Tensor.Typed.iter (Value.to_typed_tensor_exn Float value) ~f:(fun x ->
      [%test_eq: float] x (Int.to_float i)))
;;

(* This stress test checks every old handle in a long history. *)
let check_invalid_argument ~message f =
  let actual = Or_error.try_with (fun () -> ignore (f ())) in
  [%test_result: unit Or_error.t]
    actual
    ~expect:(Or_error.of_exn (Invalid_argument message))
;;

let check_donated value =
  check_invalid_argument ~message:"Fox: device value has been donated" (fun () ->
    Value.to_tensor_exn value)
;;

let invalid_indices client =
  let transfers = Transfers.create () in
  let put = Fox_jit.device_put ~client ~transfers in
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Value.Tuple2)
         (module Value.Tuple2)
         ~client
         ~transfers
         ~donate:(fun (x, _) -> [ x ])
         ~f:(fun (x, indices) -> Value.neg x, Value.gather x ~dim:0 ~indices)
         ())
  in
  let idle = bytes client in
  let indices = put (Value.indices [: 2 :]) in
  let before = bytes client in
  let scalar_bytes = before - idle in
  let donor = Tensor.zeros ~dims:[: 2; 131072 :] |> Value.of_tensor |> put in
  check_invalid_argument ~message:"Fox: index out of bounds" (fun () ->
    run (donor, indices));
  (* The indices must remain live. Only the one-scalar validity download may still own an
     allocation. The donor and both large outputs must already be gone. *)
  let immediate = bytes client in
  if immediate < before || immediate - before > scalar_bytes
  then
    raise_s
      [%message
        "Unexpected live CUDA buffers after an invalid index"
          (before : int)
          (immediate : int)
          (scalar_bytes : int)];
  check_donated donor;
  [%test_eq: int] (Transfers.donations transfers) 1;
  [%test_eq: int] (Transfers.downloaded_elements transfers) 1;
  check_released client ~before;
  let after = bytes client in
  Fox_jit.release indices;
  check_released client ~before:idle;
  print_s [%message "Invalid CUDA index after donation" (before : int) (after : int)]
;;

let donation ~dispatch client =
  let transfers = Transfers.create () in
  let dims = [: 256; 256 :] in
  let put x =
    Tensor.Typed.create Float ~dims x
    |> Value.of_typed_tensor
    |> Fox_jit.device_put ~client ~transfers
  in
  let before = bytes client in
  let delta = put 0.125 in
  let step =
    Staged.unstage
      (Fox_jit.jit'
         ~client
         ~dispatch
         ~result:`Device
         ~transfers
         ~donate:List.return
         ~f:(fun w -> Value.sub w delta)
         ())
  in
  let weights = ref (step (put 17.)) in
  Fox_jit.block_until_ready !weights;
  let baseline = Openxla.Client.bytes_in_use client in
  (* Keep the old OCaml values reachable so finalizers cannot hide leaked buffers. *)
  let history =
    List.init 127 ~f:(fun i ->
      let previous = !weights in
      weights := step previous;
      if Poly.equal dispatch `Blocking || i % 8 = 7 || i = 126
      then (
        Fox_jit.block_until_ready !weights;
        [%test_eq: int64 option] (Openxla.Client.bytes_in_use client) baseline);
      previous)
  in
  [%test_eq: int] (Transfers.uploads transfers) 2;
  [%test_eq: int] (Transfers.downloads transfers) 0;
  [%test_eq: int] (Transfers.donations transfers) 128;
  Tensor.Typed.iter (Value.to_typed_tensor_exn Float !weights) ~f:(fun x ->
    [%test_eq: float] x 1.);
  List.iter history ~f:check_donated;
  List.iter [ !weights; delta ] ~f:Fox_jit.release;
  check_released client ~before;
  print_s
    [%message
      "128 CUDA weight updates" (baseline : int64 option) (transfers : Transfers.t)]
;;

let train_embeddings client =
  let before = bytes client in
  let transfers = Transfers.create () in
  let f (table, indices) =
    let ~value:loss, ~gradient =
      grad_and_value' ~x:table ~f:(fun table ->
        Value.gather table ~dim:0 ~indices |> Value.sum)
    in
    loss, Value.sub table (Value.scale gradient 0.25)
  in
  let step =
    Staged.unstage
      (Fox_jit.jit
         (module Value.Tuple2)
         (module Value.Tuple2)
         ~client
         ~transfers
         ~donate:(fun (table, _) -> [ table ])
         ~f
         ())
  in
  let table =
    Tensor.of_list2_exn Float32 [ [ 1.0s ]; [ 2.0s ]; [ 3.0s ] ]
    |> Value.of_tensor
    |> Fox_jit.device_put ~client ~transfers
  in
  let batch rows = Tensor.of_list2_exn Int64 rows |> Value.of_tensor in
  let l1, next = step (table, batch [ [ 0L; 2L ]; [ 2L; 1L ] ]) in
  let l2, final = step (next, batch [ [ 1L; 1L ]; [ 1L; 0L ] ]) in
  check_donated table;
  check_donated next;
  [%test_eq: int] (Transfers.downloads transfers) 0;
  [%test_eq: int] (Transfers.donations transfers) 2;
  [%test_eq: Float32.t] (Value.to_float32_exn l1) 9.0s;
  [%test_eq: Float32.t] (Value.to_float32_exn l2) 6.0s;
  assert (
    Tensor.allclose
      (Value.to_tensor_exn final)
      (Tensor.of_list2_exn Float32 [ [ 0.5s ]; [ 1.0s ]; [ 2.5s ] ]));
  List.iter [ l1; l2; final ] ~f:Fox_jit.release;
  check_released client ~before
;;

let run client =
  train_embeddings client;
  donation ~dispatch:`Blocking client;
  donation ~dispatch:`Async client;
  invalid_indices client;
  let before = bytes client in
  default_results client ~before;
  Gc.full_major ();
  let collected = bytes client in
  print_s [%message "CUDA bytes after collection" (before : int) (collected : int)];
  assert (collected <= before)
;;
