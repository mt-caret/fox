open! Core
open! Ox
open! Async
open Stdlib.Bigarray
open Openxla

let main () =
  Backend.load "../../native/libopenxla.so";
  let host = genarray_of_array1 (Array1.of_array int64 c_layout [| 42L |]) in
  let buffer = Buffer.of_bigarray (Client.cpu ()) host in
  for _ = 1 to 64 do
    don't_wait_for (Openxla_async.to_bigarray_exn buffer ~kind:int64 >>| ignore)
  done;
  let queued = Buffer.reference_count buffer in
  Stdlib.at_exit (fun () ->
    let remaining = Buffer.reference_count buffer in
    Stdlib.print_endline (Sexp.to_string_hum [%message (queued : int) (remaining : int)]));
  Shutdown.at_shutdown (fun () ->
    let%map denied = Openxla_async.ready buffer in
    Stdlib.print_endline (Sexp.to_string_hum [%sexp (denied : unit Or_error.t)]));
  Shutdown.shutdown 0
;;

let () =
  upon (Scheduler.yield ()) main;
  never_returns (Scheduler.go ())
;;
