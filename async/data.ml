open! Core
open! Ox
open! Async

type completion =
  { next_step : int
  ; peak_bytes : int
  ; status : [ `Finished | `Stopped ] Or_error.t
  }
[@@deriving sexp_of]

let iter ?stop data ~start ~until ~max_bytes ~f =
  let batch_bytes = Fox_data.batch_bytes data in
  let invalid error =
    return { next_step = start; peak_bytes = 0; status = Error error }
  in
  let available = Fox_data.steps data in
  if start < 0 || until < start || Option.exists available ~f:(fun steps -> until > steps)
  then
    invalid
      (Error.create_s
         [%message
           "Invalid prefetch range" (start : int) (until : int) (available : int option)])
  else if max_bytes < batch_bytes
  then
    invalid
      (Error.create_s
         [%message
           "Prefetch budget cannot fit one batch" (max_bytes : int) (batch_bytes : int)])
  else (
    let capacity = max_bytes / batch_bytes in
    let reader, writer = Pipe.create () in
    let committed = Bvar.create () in
    let next_step = ref start in
    let peak_bytes = ref 0 in
    let stopped () = Option.exists stop ~f:Deferred.is_determined in
    let rec produce step =
      if step = until || Pipe.is_closed writer || stopped ()
      then return ()
      else if step - !next_step >= capacity
      then (
        let%bind () = Bvar.wait committed in
        produce step)
      else (
        (* A dequeue frees a Pipe slot too early. Reserve from just before allocation
           until [f] commits, including the active read and the callback's payload. *)
        peak_bytes := Int.max !peak_bytes ((step - !next_step + 1) * batch_bytes);
        let%bind result =
          Monitor.try_with_join_or_error ~extract_exn:true (fun () ->
            In_thread.run (fun () -> Fox_data.read data ~step))
        in
        Pipe.write_without_pushback_if_open writer result;
        match result with
        | Ok _ -> produce (step + 1)
        | Error _ -> return ())
    in
    let producer =
      Monitor.protect
        (fun () -> produce start)
        ~finally:(fun () ->
          Pipe.close writer;
          return ())
    in
    let rec consume () =
      if !next_step = until
      then return (Ok `Finished)
      else if stopped ()
      then return (Ok `Stopped)
      else (
        let%bind item = Pipe.read reader in
        match item with
        | _ when stopped () -> return (Ok `Stopped)
        | `Eof -> return (Ok `Finished)
        | `Ok (Error error) -> return (Error error)
        | `Ok (Ok batch) ->
          let%bind decision =
            Monitor.try_with_join_or_error ~extract_exn:true (fun () -> f batch)
          in
          (match decision with
           | Error error -> return (Error error)
           | Ok decision ->
             next_step := batch.next_step;
             (match decision with
              | `Stop -> return (Ok `Stopped)
              | `Continue ->
                Bvar.broadcast committed ();
                consume ())))
    in
    let%map status =
      Monitor.protect consume ~finally:(fun () ->
        Pipe.close_read reader;
        Bvar.broadcast committed ();
        producer)
    in
    { status; next_step = !next_step; peak_bytes = !peak_bytes })
;;
