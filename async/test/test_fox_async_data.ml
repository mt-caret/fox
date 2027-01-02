open! Core
open! Ox
open! Async
open! Fox_core
module Data = Fox_async.Data

let reader ?(vocabulary = 32) ?(order = Fox_data.Sequential) () =
  let data = Bigstring.create 64 in
  for i = 0 to 31 do
    Bigstring.set_uint16_le_exn data ~pos:(2 * i) i
  done;
  Fox_data.create_exn
    ~batch_size:2
    ~replicas:2
    ~replica:1
    ~context:2
    ~vocabulary
    ~split:`Train
    ~order
    [: data :]
;;

let show { Fox_data.step; windows; next_step = _ } =
  let rows = Value.to_tensor_exn windows in
  print_s [%message (step : int) (rows : Tensor.t)]
;;

let%expect_test "resume the same random replica after a stop with read-ahead" =
  let make () = reader ~order:(Random { seed = 1337 }) () in
  let data = make () in
  for step = 2 to 5 do
    show (Fox_data.read_exn data ~step)
  done;
  [%expect
    {|
    ((step 2) (rows ((2 3 4))))
    ((step 3) (rows ((29 30 31))))
    ((step 4) (rows ((27 28 29))))
    ((step 5) (rows ((24 25 26))))
    |}];
  let%bind stopped =
    Data.iter data ~start:2 ~until:6 ~max_bytes:71 ~f:(fun batch ->
      show batch;
      return (Ok (if batch.step = 3 then `Stop else `Continue)))
  in
  print_s [%sexp (stopped : Data.completion)];
  [%expect
    {|
    ((step 2) (rows ((2 3 4))))
    ((step 3) (rows ((29 30 31))))
    ((next_step 4) (peak_bytes 48) (status (Ok Stopped)))
    |}];
  let%bind resumed =
    Data.iter (make ()) ~start:stopped.next_step ~until:6 ~max_bytes:24 ~f:(fun batch ->
      show batch;
      return (Ok `Continue))
  in
  print_s [%sexp (resumed : Data.completion)];
  [%expect
    {|
    ((step 4) (rows ((27 28 29))))
    ((step 5) (rows ((24 25 26))))
    ((next_step 6) (peak_bytes 24) (status (Ok Finished)))
    |}];
  return ()
;;

let%expect_test "an unused error in the next payload is observed only on resume" =
  let data = reader ~vocabulary:8 () in
  let run ~start ~decision =
    Data.iter data ~start ~until:5 ~max_bytes:48 ~f:(fun batch ->
      show batch;
      return (Ok decision))
  in
  let%bind stopped = run ~start:0 ~decision:`Stop in
  print_s [%sexp (stopped : Data.completion)];
  [%expect
    {|
    ((step 0) (rows ((2 3 4))))
    ((next_step 1) (peak_bytes 48) (status (Ok Stopped)))
    |}];
  let%bind failed = run ~start:stopped.next_step ~decision:`Continue in
  print_s [%sexp (failed : Data.completion)];
  [%expect
    {|
    ((next_step 1) (peak_bytes 24)
     (status
      (Error
       ((Fox_data.read (step 1))
        ("Token outside vocabulary" (split Train) (pos 8) (id 8) (vocabulary 8))))))
    |}];
  return ()
;;

let%expect_test "failed updates do not consume their rows, even after yielding" =
  let retry ~f =
    Data.iter (reader ()) ~start:0 ~until:3 ~max_bytes:24 ~f:(fun batch ->
      show batch;
      if batch.step = 1 then f () else return (Ok `Continue))
  in
  let%bind rejected = retry ~f:(fun () -> return (Or_error.error_string "rejected")) in
  print_s [%sexp (rejected : Data.completion)];
  [%expect
    {|
    ((step 0) (rows ((2 3 4))))
    ((step 1) (rows ((6 7 8))))
    ((next_step 1) (peak_bytes 24) (status (Error rejected)))
    |}];
  let%bind raised =
    retry ~f:(fun () ->
      let%bind () = Scheduler.yield () in
      failwith "rolled back")
  in
  print_s [%sexp (raised : Data.completion)];
  [%expect
    {|
    ((step 0) (rows ((2 3 4))))
    ((step 1) (rows ((6 7 8))))
    ((next_step 1) (peak_bytes 24) (status (Error (Failure "rolled back"))))
    |}];
  return ()
;;

let%expect_test "cooperative cancellation joins a pending read and commits the active \
                 update"
  =
  let stop = Ivar.create () in
  let run () =
    Data.iter
      (reader ())
      ~start:2
      ~until:7
      ~max_bytes:48
      ~stop:(Ivar.read stop)
      ~f:(fun batch ->
        show batch;
        Ivar.fill_exn stop ();
        let%map () = Scheduler.yield () in
        Ok `Continue)
  in
  let%bind during = run () in
  print_s [%sexp (during : Data.completion)];
  [%expect
    {|
    ((step 2) (rows ((10 11 12))))
    ((next_step 3) (peak_bytes 48) (status (Ok Stopped)))
    |}];
  let%bind before = run () in
  print_s [%sexp (before : Data.completion)];
  [%expect {| ((next_step 2) (peak_bytes 0) (status (Ok Stopped))) |}];
  return ()
;;

let%expect_test "reject small budgets and partial final ranges before calling the \
                 consumer"
  =
  let run ~max_bytes ~until =
    let%map result =
      Data.iter (reader ()) ~start:3 ~until ~max_bytes ~f:(fun batch ->
        show batch;
        return (Ok `Continue))
    in
    print_s [%sexp (result : Data.completion)]
  in
  let%bind () = run ~max_bytes:23 ~until:4 in
  [%expect
    {|
    ((next_step 3) (peak_bytes 0)
     (status
      (Error
       ("Prefetch budget cannot fit one batch" (max_bytes 23) (batch_bytes 24)))))
    |}];
  let%bind () = run ~max_bytes:24 ~until:8 in
  [%expect
    {|
    ((next_step 3) (peak_bytes 0)
     (status
      (Error ("Invalid prefetch range" (start 3) (until 8) (available (7))))))
    |}];
  let%bind () = run ~max_bytes:24 ~until:3 in
  [%expect {| ((next_step 3) (peak_bytes 0) (status (Ok Finished))) |}];
  return ()
;;

let%expect_test "checkpoint a donated training state at the consumed cursor and resume" =
  let%fox update ~(state : (Value.t[@shape []])) ~(windows : (Value.t[@shape [ 1; 3 ]]))
    : (Value.t[@shape []])
    =
    Value.add state (Value.sum (Value.cast windows Float))
  in
  let update =
    Fox.jit ~dispatch:`Async ~donate:(fun (~state, ~windows:_) -> [ state ]) update
  in
  let run state ~start ~stop_after ~seed =
    let data = reader ~order:(Random { seed }) () in
    let%map result =
      Data.iter data ~start ~until:6 ~max_bytes:72 ~f:(fun batch ->
        state := update ~state:!state ~windows:batch.windows;
        return (Ok (if batch.next_step = stop_after then `Stop else `Continue)))
    in
    let status = Or_error.ok_exn result.status in
    print_s [%message (status : [ `Finished | `Stopped ]) (result.next_step : int)];
    result.next_step
  in
  let path = Filename_unix.temp_file "stream" ".ckpt" in
  Monitor.protect
    ~finally:(fun () -> Unix.unlink path)
    (fun () ->
      let seed = 1337 in
      let state = ref (Fox_jit.device_put (Value.of_float 0.)) in
      let%bind step = run state ~start:2 ~stop_after:4 ~seed in
      [%expect {| ((status Stopped) (result.next_step 4)) |}];
      let saved = Fox_async.Checkpoint.save_exn (module Value) ~path ~step ~seed !state in
      Fox_jit.release !state;
      let%bind () = saved in
      let ~step, ~seed, ~state:restored =
        Fox_checkpoint.load_exn (module Value) ~path ~like:(Value.of_float 0.)
      in
      print_s [%message (step : int) (seed : int) (restored : Value.t)];
      [%expect {| ((step 4) (seed 1337) (restored (Tensor 99 Float))) |}];
      state := Fox_jit.device_put restored;
      let%bind (_ : int) = run state ~start:step ~stop_after:7 ~seed in
      [%expect {| ((status Finished) (result.next_step 6)) |}];
      let uninterrupted = ref (Fox_jit.device_put (Value.of_float 0.)) in
      let%bind (_ : int) = run uninterrupted ~start:2 ~stop_after:7 ~seed in
      [%expect {| ((status Finished) (result.next_step 6)) |}];
      print_s
        [%message
          "" ~resumed:(!state : Value.t) ~uninterrupted:(!uninterrupted : Value.t)];
      [%expect {| ((resumed (Tensor 258 Float)) (uninterrupted (Tensor 258 Float))) |}];
      List.iter [ !state; !uninterrupted ] ~f:Fox_jit.release;
      return ())
;;

let%expect_test "a stop signal on an already committed range leaves it finished" =
  let stop = Ivar.create () in
  let run ~start =
    let%map result =
      Data.iter
        (reader ())
        ~start
        ~until:3
        ~max_bytes:24
        ~stop:(Ivar.read stop)
        ~f:(fun batch ->
          show batch;
          Ivar.fill_exn stop ();
          return (Ok `Continue))
    in
    print_s [%sexp (result : Data.completion)]
  in
  let%bind () = run ~start:2 in
  [%expect
    {|
    ((step 2) (rows ((10 11 12))))
    ((next_step 3) (peak_bytes 24) (status (Ok Finished)))
    |}];
  let%bind () = run ~start:3 in
  [%expect {| ((next_step 3) (peak_bytes 0) (status (Ok Finished))) |}];
  return ()
;;
