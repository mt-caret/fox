open! Core
open! Ox
open! Async
open! Fox_core

let main () =
  let path = (Sys.get_argv ()).(1) in
  let value = Fox_jit.device_put (Value.of_float 12.) in
  let save () = Fox_async.Checkpoint.save (module Value) ~path ~step:2 ~seed:5 value in
  don't_wait_for (save () >>| Or_error.ok_exn);
  Fox_jit.release value;
  Shutdown.at_shutdown (fun () ->
    let%map denied = save () in
    Stdlib.print_endline (Sexp.to_string_hum [%sexp (denied : unit Or_error.t)]));
  Shutdown.shutdown 0
;;

let () =
  upon (Scheduler.yield ()) main;
  never_returns (Scheduler.go ())
;;
