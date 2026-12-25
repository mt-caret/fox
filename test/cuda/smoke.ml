open! Core
open! Fox_core

let check value ~expected =
  let actual = Value.to_tensor_exn value in
  if not (Tensor.allclose expected actual)
  then raise_s [%message "CUDA result mismatch" (expected : Tensor.t) (actual : Tensor.t)]
;;

let () =
  let client = Openxla.Client.gpu ~memory_fraction:0.1 () in
  assert (String.Caseless.equal (Openxla.Client.platform_name client) "cuda");
  let module Pair = Treeable.Tuple2 (Value) (Value) in
  let predict =
    Staged.unstage
      (Fox_jit.jit
         (module Pair)
         (module Pair)
         ~client
         ~f:(fun (x, w) ->
           let y = Value.matmul x w in
           y, Value.O.(y > Value.neg y))
         ())
  in
  let x =
    Tensor.of_list2_exn Float [ [ 1.; 2.; 3. ]; [ 2.; 0.; -1. ] ] |> Value.of_tensor
  in
  let w =
    Tensor.of_list2_exn Float [ [ 1.; -1. ]; [ 0.; 2. ]; [ -1.; 1. ] ] |> Value.of_tensor
  in
  let y, positive = predict (x, w) in
  check y ~expected:(Tensor.of_list2_exn Float [ [ -2.; 6. ]; [ 3.; -3. ] ]);
  check positive ~expected:(Tensor.of_list2_exn Bool [ [ false; true ]; [ true; false ] ]);
  let gradient =
    Staged.unstage
      (Fox_jit.jit'
         ~client
         ~f:(fun x -> grad' ~x ~f:(fun v -> Value.sum Value.O.(v * v)))
         ())
  in
  check
    (gradient x)
    ~expected:(Tensor.of_list2_exn Float [ [ 2.; 4.; 6. ]; [ 4.; 0.; -2. ] ]);
  (* Both executables are warm. Reusing them should release the device buffers on every
     call, even though all the host results are still reachable. *)
  let baseline = Openxla.Client.bytes_in_use client in
  let results = List.init 32 ~f:(fun _ -> predict (x, w), gradient x) in
  (match baseline, Openxla.Client.bytes_in_use client with
   | Some before, Some after ->
     if Int64.(after > before)
     then raise_s [%message "Live CUDA memory grew" (before : int64) (after : int64)];
     printf
       "Live CUDA bytes after 64 cached JIT calls: %Ld (initially %Ld)\n%!"
       after
       before
   | _ -> ());
  let (_, flags), _ = List.last_exn results in
  check flags ~expected:(Tensor.of_list2_exn Bool [ [ false; true ]; [ true; false ] ]);
  printf "Fox JIT passed on %s\n%!" (Openxla.Client.device_kind client)
;;
