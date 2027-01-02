open! Core
open! Ox
open! Async
open! Fox_core
module Transfers = Fox_jit.Transfers
module Save = Fox_async.Checkpoint

let with_file ~f =
  let path = Filename_unix.temp_file "async" ".ckpt" in
  Monitor.protect (fun () -> f ~path) ~finally:(fun () -> Unix.unlink path)
;;

let%expect_test "a pending checkpoint owns the previous step across donation and mutation"
  =
  with_file ~f:(fun ~path ->
    let%fox increment (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
      Value.add x (Value.of_float 1.)
    in
    let transfers = Transfers.create () in
    let value = Fox_jit.device_put ~transfers (Value.of_float 6.) in
    let host = Tensor.Typed.of_list Float [ 1.; 2. ] in
    let state = value, Value.of_typed_tensor host in
    let saved = Save.save_exn (module Value.Tuple2) ~path ~step:10 ~seed:3 state in
    let extra = Save.save (module Value.Tuple2) ~path ~step:11 ~seed:4 state in
    Tensor.Typed.set host [: 1 :] 9.;
    let next = Fox.jit ~dispatch:`Async ~transfers ~donate:List.return increment value in
    let%bind rejected = extra in
    print_s [%sexp (rejected : unit Or_error.t)];
    [%expect {| (Error "Fox_async.Checkpoint: save already in progress") |}];
    let%bind () = saved in
    let ~step, ~seed, ~state:(weight, data) =
      Fox_checkpoint.load_exn (module Value.Tuple2) ~path ~like:state
    in
    print_s
      [%message
        (step : int)
          (seed : int)
          (weight : Value.t)
          (data : Value.t)
          (transfers : Transfers.t)];
    [%expect
      {|
      ((step 10) (seed 3) (weight (Tensor 6 Float))
       (data (Tensor (1 2) (dims (2)) (type_ Float)))
       (transfers
        ((uploads 1) (downloads 1) (uploaded_elements 1) (downloaded_elements 1)
         (donations 0))))
      |}];
    let%map result = Fox_async.to_tensor_exn next in
    Fox_jit.release next;
    print_s [%message (result : Tensor.t) (host : float Tensor.Typed.t)];
    [%expect {| ((result 7) (host (1 9))) |}])
;;

let owners value =
  Fox_jit.Private.with_buffer value ~f:(fun buffer ~record_download:_ ->
    Openxla.Buffer.reference_count buffer)
  |> Option.value_exn
;;

let%expect_test "failed snapshots and writes release every handle and allow a retry" =
  with_file ~f:(fun ~path ->
    let live = Fox_jit.device_put (Value.of_float 3.) in
    let stale = Fox_jit.device_put (Value.of_float 4.) in
    Fox_jit.release stale;
    let report result =
      print_s
        [%message (result : unit Or_error.t) ~owners_with_borrow:(owners live : int)]
    in
    let%bind partial =
      Save.save (module Value.Tuple2) ~path ~step:1 ~seed:0 (live, stale)
    in
    report partial;
    [%expect
      {|
      ((result (Error (Invalid_argument "Fox: device value has been released")))
       (owners_with_borrow 2))
      |}];
    let%bind invalid = Save.save (module Value) ~path ~step:(-1) ~seed:0 live in
    report invalid;
    [%expect
      {|
      ((result (Error (Invalid_argument "Fox_checkpoint: negative step")))
       (owners_with_borrow 2))
      |}];
    let%map retried = Save.save (module Value) ~path ~step:2 ~seed:0 live in
    report retried;
    [%expect {| ((result (Ok ())) (owners_with_borrow 2)) |}];
    Fox_jit.release live)
;;

let%expect_test "shutdown drains an unobserved save and rejects new snapshots" =
  with_file ~f:(fun ~path ->
    let%map report = Process.run_exn ~prog:"./shutdown.exe" ~args:[ path ] () in
    print_string report;
    [%expect {| (Error "Fox_async.Checkpoint: scheduler is shutting down") |}];
    let ~step, ~seed, ~state =
      Fox_checkpoint.load_exn (module Value) ~path ~like:(Value.of_float 0.)
    in
    print_s [%message (step : int) (seed : int) (state : Value.t)];
    [%expect {| ((step 2) (seed 5) (state (Tensor 12 Float))) |}])
;;
