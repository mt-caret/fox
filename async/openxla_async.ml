open! Core
open! Ox
open! Async
open Openxla

let queue ~max_concurrent_jobs =
  lazy
    (let jobs = Throttle.create ~max_concurrent_jobs ~continue_on_error:true in
     Shutdown.at_shutdown (fun () -> Throttle.prior_jobs_done jobs);
     jobs)
;;

let transfers = queue ~max_concurrent_jobs:4
let compilation = queue ~max_concurrent_jobs:1

let when_running (f @ local) =
  if Shutdown.is_shutting_down ()
  then Deferred.Or_error.error_string "Openxla_async: scheduler is shutting down"
  else f ()
;;

let submit queue f =
  Deferred.Or_error.try_with ~extract_exn:true (fun () ->
    Throttle.enqueue (Lazy.force queue) (fun () -> In_thread.run f))
;;

type owned = Owned of Buffer.t @@ many [@@unboxed]

let with_buffer (buffer @ local) ~(f : Buffer.t @ local -> 'a) =
  when_running (fun () ->
    match Buffer.retain buffer with
    | exception exn -> Deferred.Or_error.of_exn exn
    | handle ->
      (* Only the owned handle crosses into the worker. A submission failure can leave it
         in the cell, so consume any remaining handle on the way out. *)
      let owner = Unique.Once.Atomic.make (Owned handle) in
      let%map result =
        submit transfers (fun () ->
          let (Owned handle) = Unique.Once.Atomic.take_exn owner in
          Buffer.with_release handle f)
      in
      (match Unique.Once.Atomic.take_or_null owner with
       | Null -> ()
       | This (Owned handle) -> Buffer.release handle);
      result)
  [@nontail]
;;

let ready (buffer @ local) = with_buffer buffer ~f:Buffer.await_ready
let ready_exn (buffer @ local) = ready buffer |> Deferred.Or_error.ok_exn

let to_bigarray (buffer @ local) ~kind =
  with_buffer buffer ~f:(fun b -> Buffer.to_bigarray b ~kind)
;;

let to_bigarray_exn (buffer @ local) ~kind =
  to_bigarray buffer ~kind |> Deferred.Or_error.ok_exn
;;

let to_bf16_bits (buffer @ local) = with_buffer buffer ~f:Buffer.to_bf16_bits
let to_bf16_bits_exn (buffer @ local) = to_bf16_bits buffer |> Deferred.Or_error.ok_exn

let compile client computation =
  when_running (fun () ->
    submit compilation (fun () -> Executable.compile client computation))
;;

let compile_exn client computation =
  compile client computation |> Deferred.Or_error.ok_exn
;;

let%expect_test "a blocked worker leaves Async responsive and later submissions queued" =
  let workers = queue ~max_concurrent_jobs:1 in
  let started = Ivar.create () in
  let unblock = Ivar.create () in
  let first =
    submit workers (fun () ->
      Thread_safe.block_on_async_exn (fun () ->
        Ivar.fill_exn started ();
        Ivar.read unblock);
      failwith "worker failed")
  in
  let second = submit workers (fun () -> 42) in
  let%bind () = Ivar.read started in
  let queue = Lazy.force workers in
  let running = Throttle.num_jobs_running queue in
  let queued = Throttle.num_jobs_waiting_to_start queue in
  print_s [%message (running : int) (queued : int)];
  [%expect {| ((running 1) (queued 1)) |}];
  Ivar.fill_exn unblock ();
  let%bind error = first in
  print_s [%sexp (error : unit Or_error.t)];
  [%expect {| (Error (Failure "worker failed")) |}];
  let%map answer = second in
  print_s [%sexp (answer : int Or_error.t)];
  [%expect {| (Ok 42) |}]
;;
