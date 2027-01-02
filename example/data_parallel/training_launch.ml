open! Core
open! Ox
open! Fox_core

let check ~launched ~distributed =
  (* Without the flag, all workers would train independent models and could overwrite the
     same checkpoint. Reject the command before loading the corpus or a client. *)
  if launched && not distributed
  then invalid_arg "Pass -distributed to the trainer when using openxla-run";
  distributed
;;

let distributed =
  let%map_open.Command distributed =
    flag "-distributed" no_arg ~doc:" Join the GPU workers started by openxla-run"
  in
  check ~launched:(Option.is_some (Sys.getenv "OPENXLA_NUM_PROCESSES")) ~distributed
;;

let%expect_test "a launcher worker must join the other trainers" =
  Expect_test_helpers_core.require_does_raise (fun () ->
    check ~launched:true ~distributed:false);
  [%expect
    {| (Invalid_argument "Pass -distributed to the trainer when using openxla-run") |}]
;;

let check_replica_settings ~client settings =
  let%fox collect ~(replicas : (int[@static])) (row : (Value.t[@shape [ fields ]]))
    : (Value.t[@shape [ replicas; fields ]])
    =
    Fox.Parallel.all_gather row
  in
  let replicas = Openxla.Client.device_count client in
  let inputs =
    Iarray.map settings ~f:(fun values ->
      Tensor.of_list Int64 (Iarray.to_list values |> List.map ~f:snd) |> Value.of_tensor)
  in
  let gathered = Fox.pmap ~client ~result:`Host (collect ~replicas) inputs in
  let rows = Value.to_typed_tensor_exn Int64 gathered.:(0) in
  for replica = 1 to replicas - 1 do
    Iarray.iteri settings.:(0) ~f:(fun i (field, _) ->
      let read r = Tensor.Typed.get rows [: r; i :] in
      if not (Int64.equal (read 0) (read replica))
      then
        raise_s
          [%message "Workers disagree with replica zero" (replica : int) (field : string)])
  done
;;

let check_worker_settings ~client settings =
  let local = Openxla.Client.local_device_count client in
  if local < Openxla.Client.device_count client
  then check_replica_settings ~client (Iarray.init local ~f:(fun _ -> settings))
;;

let%expect_test "replicas must agree on the exact seed and checkpoint step" =
  let open Expect_test_helpers_core in
  let client = Openxla.Client.cpus ~count:2 in
  let settings ~seed ~step = [: "seed", seed; "start", step :] in
  let first = settings ~seed:Int64.max_value ~step:12L in
  let check second = check_replica_settings ~client [: first; second :] in
  check first;
  [%expect {| |}];
  require_does_raise (fun () -> check (settings ~seed:Int64.(max_value - 1L) ~step:12L));
  [%expect
    {|
    ("Workers disagree with replica zero"
      (replica 1)
      (field   seed))
    |}];
  require_does_raise (fun () -> check (settings ~seed:Int64.max_value ~step:11L));
  [%expect
    {|
    ("Workers disagree with replica zero"
      (replica 1)
      (field   start))
    |}]
;;
