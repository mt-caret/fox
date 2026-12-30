open! Core
open! Ox
open! Fox_core
module Client = Openxla.Client

let%fox step
  ~(weights : (Value.t[@shape [ 2 ]]))
  ~(features : (Value.t[@shape [ batch; 2 ]]))
  ~(targets : (Value.t[@shape [ batch ]]))
  : (Value.t[@shape [ 2 ]])
  =
  let%fox loss (weights : (Value.t[@shape [ 2 ]])) : (Value.t[@shape []]) =
    let residual = Value.sub (Value.matmul features weights) targets in
    Value.mean (Value.mul residual residual)
  in
  let local_gradient = (Fox.grad loss [@fox]) weights in
  let gradient = Fox.Parallel.pmean local_gradient in
  let rate = Value.broadcast (Value.of_float 0.25) ~dims:(Value.dims gradient) in
  Value.sub weights (Value.mul rate gradient)
;;

(* Fit y = 3x - 2. Each replica sees a different part of the interval [-1, 1]. *)
let batch ~total ~start ~size =
  let xs =
    List.init size ~f:(fun i ->
      (2. *. Float.of_int (start + i) /. Float.of_int (total - 1)) -. 1.)
  in
  let features =
    List.map xs ~f:(fun x -> [ x; 1. ]) |> Tensor.of_list2_exn Float |> Value.of_tensor
  in
  let targets =
    List.map xs ~f:(fun x -> (3. *. x) -. 2.) |> Tensor.of_list Float |> Value.of_tensor
  in
  ~features, ~targets
;;

let train client =
  let local_devices = Client.local_device_count client in
  let replicas = Client.device_count client in
  let process = Client.process_index client in
  let size = 4 in
  let total = size * replicas in
  let batches =
    Iarray.init local_devices ~f:(fun device ->
      let replica = (process * local_devices) + device in
      let ~features, ~targets = batch ~total ~start:(replica * size) ~size in
      let put x = Fox_jit.device_put ~client ~device x in
      ~features:(put features), ~targets:(put targets))
  in
  let initial = Value.of_tensor (Tensor.of_list Float [ 0.; 0. ]) in
  let weights = ref (Fox_jit.device_put_replicated (module Value) ~client initial) in
  let run =
    Fox.pmap ~client ~donate:(fun (~weights, ~features:_, ~targets:_) -> [ weights ]) step
  in
  let steps = 64 in
  for _ = 1 to steps do
    weights
    := run
         (Iarray.mapi !weights ~f:(fun device weights ->
            let ~features, ~targets = batches.:(device) in
            ~weights, ~features, ~targets))
  done;
  Iarray.iter batches ~f:(fun (~features, ~targets) ->
    Fox_jit.release features;
    Fox_jit.release targets);
  (* Reuse the same step for a single-device reference. Check every replica, including the
     workers that do not print the result. *)
  let reference = Fox.jit ~result:`Host step in
  let ~features, ~targets = batch ~total ~start:0 ~size:total in
  let expected =
    Fn.apply_n_times
      ~n:steps
      (fun weights -> reference ~weights ~features ~targets)
      initial
    |> Value.to_tensor_exn
  in
  Iarray.iteri !weights ~f:(fun device weights ->
    let actual = Value.to_tensor_exn weights in
    Fox_jit.release weights;
    if not (Tensor.allclose expected actual)
    then
      raise_s
        [%message
          (process : int) (device : int) (expected : Tensor.t) (actual : Tensor.t)];
    if process = 0 && device = 0
    then
      print_s
        [%message
          (replicas : int) (steps : int) (expected : Tensor.t) (actual : Tensor.t)])
;;

let command =
  Command.basic
    ~summary:"Compare data-parallel training with a single global batch"
    (let%map_open.Command cuda =
       flag "-cuda" no_arg ~doc:" Use the first two visible GPUs"
     and distributed =
       flag "-distributed" no_arg ~doc:" Use one GPU per openxla-run worker"
     in
     fun () ->
       let client =
         match cuda, distributed with
         | false, false -> Client.cpus ~count:2
         | true, false -> Client.gpus ~devices:[: 0; 1 :] ()
         | false, true -> Client.distributed_gpus_from_env ~devices:[: 0 :] ()
         | true, true -> invalid_arg "Choose either -cuda or -distributed"
       in
       train client;
       Client.shutdown client)
;;

let () = Command_unix.run command
