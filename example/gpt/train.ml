open! Core
open! Ox
open! Fox_core
open! Gpt
module Opt = Fox_optim.Make (Model)
module State = Opt.State

let state_spec = Fox.Spec.tree (module State)

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; 65 ]]
    ; dropout_key : Value.t [@shape []]
    ; learning_rate : Value.t [@shape []]
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]
end

let%fox update
  ~(precision : (Matmul_precision.t[@static]))
  ~(bf16 : (bool[@static]))
  ((~params:weights, ..) as state : (State.t[@fox.spec state_spec]))
  ({ windows; dropout_key; learning_rate; first_moment; second_moment } : Batch.t)
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let ~ids, ~targets = (Gpt_inputs.tokens [@fox]) windows in
  let mask : (Value.t[@shape [ batch; 64; 384 ]]) =
    (Fox_random.dropout_mask_from_key
       ~rate:Model.dropout
       ~dims:(Iarray.append (Value.dims ids) [: Model.width :]) [@fox])
      dropout_key
  in
  let%fox loss (weights : Model.t) : (Value.t[@shape []]) =
    (Fox_loss.Sparse.cross_entropy () [@fox])
      ~targets
      ((Model.forward ~precision ~bf16 () [@fox]) ~mask weights ids)
  in
  let ~value:loss, ~gradient:gradients = (Fox.grad_and_value loss [@fox]) weights in
  let gradients = (Opt.clip_by_global_norm ~max_norm:1. [@fox]) gradients in
  let corrections = ~first_moment, ~second_moment in
  let state =
    (Opt.adamw ~weight_decay:0.1 () [@fox]) ~learning_rate ~corrections ~gradients state
  in
  ~state, ~loss
;;

let%fox evaluate
  ~(precision : (Matmul_precision.t[@static]))
  ~(bf16 : (bool[@static]))
  (weights : Model.t)
  (windows : (Value.t[@shape [ batch; 65 ]]))
  : loss:(Value.t[@shape []]) * accuracy:(Value.t[@shape []])
  =
  let ~ids, ~targets = (Gpt_inputs.tokens [@fox]) windows in
  let logits = (Model.forward ~precision ~bf16 () [@fox]) weights ids in
  let loss = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
  let accuracy = (Fox_loss.Sparse.accuracy () [@fox]) ~targets logits in
  ~loss, ~accuracy
;;

let%fox predict
  ~(precision : (Matmul_precision.t[@static]))
  ~(bf16 : (bool[@static]))
  (weights : Model.t)
  ~(ids : (Value.t[@shape [ 1; 64 ]]))
  ~(position : (Value.t[@shape []]))
  : (Value.t[@shape [ vocabulary ]])
  =
  let scores = (Model.forward ~precision ~bf16 () [@fox]) weights ids in
  Value.reshape scores ~dims:[: Model.context; -1 :]
  |> Value.gather ~dim:0 ~indices:position
;;

let leaves state = Value_tree.flatten (State.tree_of_t state)

let upload_state ~client state =
  let tree = State.tree_of_t state in
  let uploaded = ref [] in
  match
    Value_tree.flatten tree
    |> List.map ~f:(fun x ->
      let v = Fox_jit.device_put ~client x in
      uploaded := v :: !uploaded;
      v)
    |> fun values ->
    List.iter values ~f:Fox_jit.block_until_ready;
    Value_tree.unflatten values ~def:(Value_tree.to_def tree) |> State.t_of_tree
  with
  | state -> state
  | exception exn ->
    List.iter !uploaded ~f:Fox_jit.release;
    raise exn
;;

let generate ~client ~precision ~bf16 ~length ~seed ~prompt (corpus : Corpus.t) weights =
  let predict = Fox.jit ~client ~result:`Host (predict ~precision ~bf16) in
  let rng = Splittable_random.of_int seed in
  let text = Buffer.create (String.length prompt + length) in
  Buffer.add_string text prompt;
  for _ = 1 to length do
    let ~ids, ~position = Corpus.generation_input corpus text in
    let logits = predict weights ~ids ~position |> Value.to_typed_tensor_exn Float32 in
    let scores =
      Array.mapi corpus.chars ~f:(fun i _ ->
        Tensor.Typed.get logits [: i :] |> Float32.to_float)
    in
    if not (Array.for_all scores ~f:Float.is_finite)
    then failwith "Non-finite generation logits";
    let max = Array.fold scores ~init:Float.neg_infinity ~f:Float.max in
    let probs = Array.map scores ~f:(fun x -> Float.exp ((x -. max) /. 0.8)) in
    let u = Splittable_random.unit_float rng *. Array.sum (module Float) probs ~f:Fn.id in
    let rec sample i u =
      if i = Array.length probs - 1 || Float.(u < probs.(i))
      then corpus.chars.(i)
      else sample (i + 1) (u -. probs.(i))
    in
    Buffer.add_char text (sample 0 u)
  done;
  print_endline (Buffer.contents text)
;;

let report evaluate ~corpus weights ~step =
  let batches = 8 in
  let totals =
    Array.init batches ~f:(fun batch_index ->
      let windows = Corpus.validation corpus ~batch_index in
      let ~loss, ~accuracy = evaluate weights windows in
      ~loss:(Value.to_float_exn loss), ~accuracy:(Value.to_float_exn accuracy))
  in
  let avg f = Array.sum (module Float) totals ~f /. Float.of_int batches in
  let loss = avg (fun (~loss, ..) -> loss) in
  let accuracy = avg (fun (~accuracy, ..) -> accuracy) in
  if not (Float.is_finite loss) then failwith "Non-finite validation loss";
  print_s [%message "Validation" (step : int) (loss : float) (accuracy : float)]
;;

let now = Or_error.ok_exn Core_unix.Clock.gettime
let milliseconds ~start ~stop = Int63.(to_float (stop - start)) /. 1e6

module Timings = struct
  type t =
    { upload_ms : float
    ; update_ms : float
    ; loss : float
    }

  let report samples ~pipeline ~warmup ~elapsed_ms ~transfers =
    let final_loss = (List.hd_exn samples).loss in
    let samples = List.rev samples in
    let first = List.hd_exn samples in
    let samples = List.drop samples warmup in
    let n = List.length samples in
    let tokens = Float.of_int (Corpus.batch_size * Model.context) in
    let end_to_end_seconds = elapsed_ms /. 1000. in
    let end_to_end_tokens_per_second = tokens *. Float.of_int n /. end_to_end_seconds in
    if pipeline
    then
      print_s
        [%message
          "Pipelined updates"
            (warmup : int)
            (n : int)
            ~first_loss:(first.loss : float)
            (final_loss : float)
            (end_to_end_seconds : float)
            (end_to_end_tokens_per_second : float)
            (transfers : Fox_jit.Transfers.t)]
    else (
      let median f =
        let values = Array.of_list_map samples ~f in
        Array.sort values ~compare:Float.compare;
        (values.((n - 1) / 2) +. values.(n / 2)) /. 2.
      in
      let median_upload_ms = median (fun t -> t.upload_ms) in
      let median_update_ms = median (fun t -> t.update_ms) in
      let median_upload_and_update_ms = median (fun t -> t.upload_ms +. t.update_ms) in
      let update_tokens_per_second = tokens *. 1000. /. median_update_ms in
      print_s
        [%message
          "Blocking updates"
            (warmup : int)
            (n : int)
            ~first_loss:(first.loss : float)
            (final_loss : float)
            ~first_update_ms:(first.update_ms : float)
            (median_upload_ms : float)
            (median_update_ms : float)
            (median_upload_and_update_ms : float)
            (update_tokens_per_second : float)
            (end_to_end_seconds : float)
            (end_to_end_tokens_per_second : float)
            (transfers : Fox_jit.Transfers.t)])
  ;;
end

let check_checkpoint_path_exn path =
  let directory = Filename.dirname path in
  if String.is_empty path || String.is_suffix path ~suffix:"/"
  then invalid_arg "-checkpoint requires a file path";
  (try
     match (Core_unix.stat directory).st_kind with
     | S_DIR -> Core_unix.access_exn directory [ `Write; `Exec ]
     | _ -> invalid_arg "Not a directory"
   with
   | exn -> Exn.reraise exn (sprintf "Cannot write -checkpoint in %S" directory));
  match (Core_unix.stat path).st_kind with
  | S_REG -> ()
  | exception Core_unix.Unix_error (ENOENT, _, _) -> ()
  | _ -> invalid_arg (sprintf "-checkpoint %S is not a regular file" path)
;;

module Pending = struct
  type t =
    { step : int
    ; rate : float
    ; loss : Value.t
    ; upload_ms : float
    ; update_ms : float
    }
end

let train
  ~client
  ~data
  ~precision
  ~bf16
  ~steps
  ~stop_after
  ~checkpoint
  ~resume
  ~benchmark
  ~pipeline
  ~check_indices
  ~warmup
  ~length
  ~prompt
  =
  if length < 0 then invalid_arg "-generate must be nonnegative";
  Option.iter checkpoint ~f:check_checkpoint_path_exn;
  let corpus = Corpus.load ?data () in
  if length > 0 then Corpus.check_prompt_exn corpus prompt;
  let vocabulary = Array.length corpus.chars in
  let ~step:start, ~seed, ~state =
    let initial = Model.create ~vocabulary ~seed:42 |> Opt.init in
    match resume with
    | Some path -> Fox_checkpoint.load_exn (module State) ~path ~like:initial
    | None -> ~step:0, ~seed:42, ~state:initial
  in
  let stop = Option.value stop_after ~default:steps in
  if steps < 2 || start < 0 || stop < start || stop > steps
  then invalid_arg "Require steps >= 2 and checkpoint step <= stop-after <= steps";
  if benchmark && (warmup < 0 || warmup >= stop - start)
  then invalid_arg "Benchmark warmup must leave at least one measured update";
  let parameters =
    Model.tree_of_t (State.params state)
    |> Value_tree.flatten
    |> List.sum (module Int) ~f:(fun w -> Tensor.length (Value.to_tensor_exn w))
  in
  print_s
    [%message
      "GPT"
        ~device:(Openxla.Client.device_kind client : string)
        (parameters : int)
        (vocabulary : int)
        (precision : Matmul_precision.t)
        (bf16 : bool)
        (pipeline : bool)
        (check_indices : bool)
        (steps : int)
        (start : int)];
  let state = ref (upload_state ~client state) in
  let transfers =
    Fox_jit.Transfers.create ~measure_uploads:(benchmark && not pipeline) ()
  in
  let update =
    Fox.jit
      ~client
      ~transfers
      ~dispatch:(if pipeline then `Async else `Blocking)
      ~pack_scalars:true
      ~check_indices
      ~donate:(fun (state, _) -> leaves state)
      (update ~precision ~bf16)
  in
  let evaluate = Fox.jit ~client ~result:`Host (evaluate ~precision ~bf16) in
  let timed = ref [] in
  let wall_start = ref Int63.zero in
  let pending = Queue.create () in
  let finish () =
    let { Pending.step; rate; loss; upload_ms; update_ms } = Queue.dequeue_exn pending in
    Exn.protect
      ~finally:(fun () -> Fox_jit.release loss)
      ~f:(fun () ->
        if benchmark || step = start + 1 || step = stop || step % 100 = 0
        then (
          let loss = Value.to_float_exn loss in
          if not (Float.is_finite loss) then failwith "Non-finite training loss";
          if benchmark
          then timed := { Timings.upload_ms; update_ms; loss } :: !timed
          else if pipeline
          then print_s [%message "Training" (step : int) (loss : float) (rate : float)]
          else
            print_s
              [%message
                "Training" (step : int) (loss : float) (update_ms : float) (rate : float)])
        else if pipeline
        then Fox_jit.block_until_ready loss)
  in
  (* All outputs of one OpenXLA dispatch share a completion event. Waiting on the loss
     also waits for the optimizer. [upload_state] already waited for the initial state,
     including when there are no warmup steps. *)
  let drain () =
    while not (Queue.is_empty pending) do
      finish ()
    done
  in
  Exn.protect
    ~finally:(fun () ->
      Queue.iter pending ~f:(fun t -> Fox_jit.release t.loss);
      List.iter (leaves !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      if not benchmark then report evaluate ~corpus (State.params !state) ~step:start;
      for i = start to stop - 1 do
        if benchmark && i = start + warmup
        then (
          drain ();
          wall_start := now Monotonic);
        let step = i + 1 in
        let windows = Corpus.train corpus ~step ~seed in
        let dropout_key =
          Fox_random.fold_in (Fox_random.key (seed + 1)) step |> Fox_random.device_key
        in
        let rate =
          if benchmark
          then 0.0003
          else
            Fox_optim.cosine_decay
              ~steps
              ~step:i
              ~warmup_steps:(Int.min 50 (steps / 10))
              ~peak:0.0003
              ~final:0.00003
        in
        let learning_rate = Value.of_float ~type_:Float32 rate in
        let ~first_moment, ~second_moment = Opt.corrections ~type_:Float32 ~step () in
        let batch : Batch.t =
          { windows; dropout_key; learning_rate; first_moment; second_moment }
        in
        let before = now Monotonic in
        let ~state:next, ~loss = update !state batch in
        let elapsed_ms = milliseconds ~start:before ~stop:(now Monotonic) in
        state := next;
        let upload_ms =
          Fox_jit.Transfers.last_upload transfers
          |> Option.value_map ~default:0. ~f:Time_ns.Span.to_ms
        in
        let update_ms = elapsed_ms -. upload_ms in
        Queue.enqueue pending { Pending.step; rate; loss; upload_ms; update_ms };
        (* Keep at most one outstanding update between iterations. *)
        if (not pipeline) || Queue.length pending > 1 then finish ()
      done;
      drain ();
      if benchmark
      then
        Timings.report
          !timed
          ~pipeline
          ~warmup
          ~elapsed_ms:(milliseconds ~start:!wall_start ~stop:(now Monotonic))
          ~transfers;
      Option.iter checkpoint ~f:(fun path ->
        Fox_checkpoint.save (module State) ~path ~seed ~step:stop !state);
      if (not benchmark) && stop > start
      then report evaluate ~corpus (State.params !state) ~step:stop;
      if length > 0
      then
        generate
          ~client
          ~precision
          ~bf16
          ~length
          ~seed
          ~prompt
          corpus
          (State.params !state))
;;

let command =
  Command.basic
    ~summary:"Train or resume a six-layer character-level GPT on Tiny Shakespeare"
  @@
  let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Run on the GPU"
  and data =
    flag "-data" (optional string) ~doc:"FILE Read local text instead of Tiny Shakespeare"
  and steps =
    flag "-steps" (optional_with_default 1000 int) ~doc:"N Total schedule length"
  and stop_after = flag "-stop-after" (optional int) ~doc:"N Stop at this absolute step"
  and checkpoint =
    flag "-checkpoint" (optional string) ~doc:"FILE Save weights and optimizer"
  and resume =
    flag "-resume" (optional string) ~doc:"FILE Restore weights, optimizer, step and seed"
  and benchmark =
    flag "-benchmark" no_arg ~doc:" Use a fixed learning rate and skip evaluation"
  and pipeline =
    flag
      "-pipeline"
      no_arg
      ~doc:" Submit the next update before waiting for the previous loss"
  and no_check_indices =
    flag
      "-no-check-indices"
      no_arg
      ~doc:" Skip index bounds checks in the training update"
  and warmup =
    flag "-warmup" (optional_with_default 20 int) ~doc:"N Untimed benchmark steps"
  and bf16 =
    flag "-bf16" no_arg ~doc:" Use Bfloat16 for the four linear projections in each block"
  and precision =
    flag
      "-precision"
      (optional
         (Arg_type.create (function
           | "default" -> `Default
           | "high" -> `High
           | "highest" -> `Highest
           | _ -> invalid_arg "Expected default, high or highest")))
      ~doc:"LEVEL Matmul precision (default, high or highest). Benchmark uses highest."
  and length =
    flag "-generate" (optional_with_default 0 int) ~doc:"N Generate N characters"
  and prompt =
    flag "-prompt" (optional_with_default "ROMEO:\n" string) ~doc:"TEXT Generation prefix"
  in
  fun () ->
    let client = if cuda then Openxla.Client.gpu () else Openxla.Client.cpu () in
    let precision =
      Option.value precision ~default:(if benchmark then `Highest else `Default)
    in
    train
      ~client
      ~data
      ~precision
      ~bf16
      ~steps
      ~stop_after
      ~checkpoint
      ~resume
      ~benchmark
      ~pipeline
      ~check_indices:(not no_check_indices)
      ~warmup
      ~length
      ~prompt
;;

let () = Command_unix.run command
