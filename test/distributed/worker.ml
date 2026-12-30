open! Core
open! Ox
open! Fox_core
module Client = Openxla.Client

let%fox gather ~(table : (Value.t[@shape [ rows ]])) ~(indices : (Value.t[@shape [ n ]]))
  : (Value.t[@shape [ n ]])
  =
  Value.gather table ~dim:0 ~indices |> Fox.Parallel.psum
;;

let () =
  let client = Client.distributed_gpus_from_env ~devices:[: 0 :] () in
  let rank = Client.process_index client in
  let run =
    Fox.pmap ~client ~result:`Host ~donate:(fun (~table, ~indices:_) -> [ table ]) gather
  in
  let table () =
    let shards =
      Fox_jit.device_put_sharded (module Value) ~client (fun ~replica ->
        let x = Float.of_int replica in
        Value.of_tensor (Tensor.of_list Float [ 10. +. x; 20. +. x ]))
    in
    shards.:(0)
  in
  let first = table () in
  (* Only rank one has a bad index. Both workers need to observe it in the same call, then
     enter the next collective together. *)
  let invalid =
    Or_error.try_with (fun () ->
      run [: ~table:first, ~indices:(Value.indices [: 2 * rank :]) :])
  in
  let first_owner = Or_error.try_with (fun () -> Fox_jit.block_until_ready first) in
  let recovered = run [: ~table:(table ()), ~indices:(Value.indices [: rank :]) :] in
  let%fox collect (x : (Value.t[@shape []])) : (Value.t[@shape [ 2 ]]) =
    let scale = Float.of_int (Fox.Parallel.axis_size ()) in
    Fox.Parallel.all_gather (Value.mul x (Value.of_float scale))
  in
  let exchanged =
    Fox.pmap
      ~client
      ~result:`Host
      (Fox.vjp collect)
      [: ( Value.of_float (Float.of_int (rank + 1))
         , Value.of_tensor (Tensor.of_list Float [ Float.of_int rank; 5. ]) )
      :]
  in
  let ~value, ~cotangent = exchanged.:(0) in
  Client.shutdown client;
  [%message
    (rank : int)
      (invalid : Value.t iarray Or_error.t)
      (first_owner : unit Or_error.t)
      (recovered : Value.t iarray)
      (value : Value.t)
      (cotangent : Value.t)]
  |> Sexp.to_string
  |> print_endline
;;
