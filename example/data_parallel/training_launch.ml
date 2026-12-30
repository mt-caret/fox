open! Core
open! Ox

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
