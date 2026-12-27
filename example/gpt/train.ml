open! Core
open! Fox_core
module Opt = Fox_optim.Make (Model)
module State = Opt.State

let state_spec = Fox.Spec.tree (module State)

module Batch = struct
  type t =
    { ids : Value.t [@shape [ batch; 64 ]]
    ; targets : Value.t [@shape [ batch; 64 ]]
    ; mask : Value.t [@shape [ batch; 64; 384 ]]
    ; learning_rate : Value.t [@shape []]
    ; correct_m : Value.t [@shape []]
    ; correct_v : Value.t [@shape []]
    }
  [@@deriving fox]
end

let%fox update
  ~(precision : (Matmul_precision.t[@static]))
  ((weights, _) as state : (State.t[@fox.spec state_spec]))
  ({ ids; targets; mask; learning_rate; correct_m; correct_v } : Batch.t)
  : (State.t[@fox.spec state_spec]) * (Value.t[@shape []])
  =
  let%fox loss (weights : Model.t) : (Value.t[@shape []]) =
    Fox_loss.Sparse.cross_entropy ~targets (Model.forward ~precision ~mask weights ids)
  in
  let loss, gradients = (Fox.grad_and_value loss [@fox]) weights in
  let gradients = Opt.clip_by_global_norm ~max_norm:1. gradients in
  let corrections = correct_m, correct_v in
  Opt.adamw ~learning_rate ~weight_decay:0.1 ~corrections ~gradients state, loss
;;

let%fox evaluate
  ~(precision : (Matmul_precision.t[@static]))
  (weights : Model.t)
  (ids : (Value.t[@shape [ batch; 64 ]]))
  (targets : (Value.t[@shape [ batch; 64 ]]))
  : (Value.t[@shape []]) * (Value.t[@shape []])
  =
  let logits = Model.forward ~precision weights ids in
  Fox_loss.Sparse.cross_entropy ~targets logits, Fox_loss.Sparse.accuracy ~targets logits
;;

let%fox predict
  ~(precision : (Matmul_precision.t[@static]))
  (weights : Model.t)
  (ids : (Value.t[@shape [ 1; 64 ]]))
  (position : (Value.t[@shape []]))
  : (Value.t[@shape [ vocabulary ]])
  =
  let scores = Model.forward ~precision weights ids in
  Value.reshape scores ~dims:[: Model.context; -1 :]
  |> Value.gather ~dim:0 ~indices:position
;;

let leaves state = Value_tree.flatten (State.tree_of_t state)

let upload (type a) (module T : Treeable.S with type t = a) ~client ?transfers (input : a)
  =
  let tree = T.tree_of_t input in
  let uploaded = ref [] in
  match
    Value_tree.flatten tree
    |> List.map ~f:(fun x ->
      let v = Fox_jit.device_put ~client ?transfers x in
      uploaded := v :: !uploaded;
      v)
    |> fun values ->
    List.iter values ~f:Fox_jit.block_until_ready;
    Value_tree.unflatten values ~def:(Value_tree.to_def tree) |> T.t_of_tree
  with
  | state -> state
  | exception exn ->
    List.iter !uploaded ~f:Fox_jit.release;
    raise exn
;;

let generate ~client ~precision ~length ~seed ~prompt (corpus : Corpus.t) weights =
  if String.is_empty prompt then invalid_arg "Empty prompt";
  let predict = Fox.jit ~client ~result:`Host (predict ~precision) in
  let rng = Splittable_random.of_int seed in
  let text = Buffer.create (String.length prompt + length) in
  Buffer.add_string text prompt;
  for _ = 1 to length do
    let n = Int.min (Buffer.length text) Model.context in
    let start = Buffer.length text - n in
    let tokens =
      Iarray.init Model.context ~f:(fun i ->
        if i < n then Map.find_exn corpus.encode (Buffer.nth text (start + i)) else 0)
      |> Tensor.indices
      |> Tensor.reshape ~dims:[: 1; Model.context :]
      |> Value.of_tensor
    in
    (* Padding is on the right. The causal mask keeps it out of the last real row. *)
    let position = Value.of_i64 (Ox_kernel.I64.of_int (n - 1)) in
    let logits = predict weights tokens position |> Value.to_typed_tensor_exn Float32 in
    let scores =
      Array.mapi corpus.chars ~f:(fun i _ ->
        Tensor.Typed.get logits [: i :] |> Float32.to_float)
    in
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
  let avg f = List.sum (module Float) (List.range 0 batches) ~f /. Float.of_int batches in
  let totals =
    Array.init batches ~f:(fun batch_index ->
      let x, y = Corpus.validation corpus ~batch_index in
      let loss, accuracy = evaluate weights x y in
      Value.to_float_exn loss, Value.to_float_exn accuracy)
  in
  let loss = avg (fun i -> fst totals.(i)) in
  let accuracy = avg (fun i -> snd totals.(i)) in
  if not (Float.is_finite loss) then failwith "Non-finite validation loss";
  print_s [%message "Validation" (step : int) (loss : float) (accuracy : float)]
;;

let now = Or_error.ok_exn Core_unix.Clock.gettime
let milliseconds a b = Int63.(to_float (b - a)) /. 1e6

module Timings = struct
  type t =
    { upload_ms : float
    ; update_ms : float
    ; loss : float
    }

  let report samples ~warmup ~elapsed_ms ~transfers =
    let final_loss = (List.hd_exn samples).loss in
    let samples = List.rev samples in
    let first = List.hd_exn samples in
    let samples = List.drop samples warmup in
    let n = List.length samples in
    let median f =
      let values = Array.of_list_map samples ~f in
      Array.sort values ~compare:Float.compare;
      (values.((n - 1) / 2) +. values.(n / 2)) /. 2.
    in
    let median_upload_ms = median (fun t -> t.upload_ms) in
    let median_update_ms = median (fun t -> t.update_ms) in
    let median_upload_and_update_ms = median (fun t -> t.upload_ms +. t.update_ms) in
    let tokens = Float.of_int (Corpus.batch_size * Model.context) in
    let update_tokens_per_second = tokens *. 1000. /. median_update_ms in
    let end_to_end_seconds = elapsed_ms /. 1000. in
    let end_to_end_tokens_per_second = tokens *. Float.of_int n /. end_to_end_seconds in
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
          (transfers : Fox_jit.Transfers.t)]
  ;;
end

let train
  ~client
  ~precision
  ~steps
  ~stop_after
  ~checkpoint
  ~resume
  ~benchmark
  ~warmup
  ~length
  ~prompt
  =
  let corpus = Corpus.load () in
  let vocabulary = Array.length corpus.chars in
  let start, seed, state =
    let initial = Model.create ~vocabulary ~seed:42 |> Opt.init in
    match resume with
    | Some path -> Fox_checkpoint.load (module State) ~path ~like:initial
    | None -> 0, 42, initial
  in
  let stop = Option.value stop_after ~default:steps in
  if steps < 2 || start < 0 || stop < start || stop > steps || length < 0
  then invalid_arg "Require steps >= 2 and checkpoint step <= stop-after <= steps";
  if benchmark && (warmup < 0 || warmup >= stop - start)
  then invalid_arg "Benchmark warmup must leave at least one measured update";
  let parameters =
    Model.tree_of_t (fst state)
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
        (steps : int)
        (start : int)];
  let state = ref (upload (module State) ~client state) in
  let transfers = Fox_jit.Transfers.create () in
  let update =
    Fox.jit
      ~client
      ~transfers
      ~donate:(fun (state, _) -> leaves state)
      (update ~precision)
  in
  let evaluate = Fox.jit ~client ~result:`Host (evaluate ~precision) in
  let timed = ref [] in
  let wall_start = ref Int63.zero in
  Exn.protect
    ~finally:(fun () -> List.iter (leaves !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      if not benchmark then report evaluate ~corpus (fst !state) ~step:start;
      for i = start to stop - 1 do
        if benchmark && i = start + warmup then wall_start := now Monotonic;
        let step = i + 1 in
        let ids, targets = Corpus.train corpus ~step ~seed in
        let mask =
          Fox_random.dropout_mask
            ~rate:Model.dropout
            ~dims:[: Corpus.batch_size; Model.context; Model.width :]
            (Fox_random.fold_in (Fox_random.key (seed + 1)) step)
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
        let correct_m, correct_v = Fox_optim.corrections ~type_:Float32 ~step () in
        let batch : Batch.t =
          { ids; targets; mask; learning_rate; correct_m; correct_v }
        in
        let before = now Monotonic in
        (* Wait for all six inputs only when measuring uploads separately. *)
        let batch =
          if benchmark then upload (module Batch) ~client ~transfers batch else batch
        in
        let ready = now Monotonic in
        let loss, update_ms =
          Exn.protect
            ~finally:(fun () ->
              if benchmark
              then
                List.iter (Batch.tree_of_t batch |> Value_tree.flatten) ~f:Fox_jit.release)
            ~f:(fun () ->
              let next, loss = update !state batch in
              let finished = now Monotonic in
              state := next;
              loss, milliseconds ready finished)
        in
        Exn.protect
          ~finally:(fun () -> Fox_jit.release loss)
          ~f:(fun () ->
            if benchmark || i = start || step = stop || step % 100 = 0
            then (
              let loss = Value.to_float_exn loss in
              if not (Float.is_finite loss) then failwith "Non-finite training loss";
              if benchmark
              then
                timed
                := { Timings.upload_ms = milliseconds before ready; update_ms; loss }
                   :: !timed
              else
                print_s
                  [%message
                    "Training"
                      (step : int)
                      (loss : float)
                      (update_ms : float)
                      (rate : float)]))
      done;
      if benchmark
      then
        Timings.report
          !timed
          ~warmup
          ~elapsed_ms:(milliseconds !wall_start (now Monotonic))
          ~transfers;
      Option.iter checkpoint ~f:(fun path ->
        Fox_checkpoint.save (module State) ~path ~seed ~step:stop !state);
      if not benchmark then report evaluate ~corpus (fst !state) ~step:stop;
      if length > 0
      then generate ~client ~precision ~length ~seed ~prompt corpus (fst !state))
;;

let command =
  Command.basic
    ~summary:"Train or resume a six-layer character-level GPT on Tiny Shakespeare"
  @@
  let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Run on the GPU"
  and steps =
    flag "-steps" (optional_with_default 1000 int) ~doc:"N Total schedule length"
  and stop_after = flag "-stop-after" (optional int) ~doc:"N Stop at this absolute step"
  and checkpoint =
    flag "-checkpoint" (optional string) ~doc:"FILE Save weights and optimizer"
  and resume =
    flag "-resume" (optional string) ~doc:"FILE Restore weights, optimizer, step and seed"
  and benchmark =
    flag "-benchmark" no_arg ~doc:" Use a fixed learning rate and skip evaluation"
  and warmup =
    flag "-warmup" (optional_with_default 20 int) ~doc:"N Untimed benchmark steps"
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
      ~precision
      ~steps
      ~stop_after
      ~checkpoint
      ~resume
      ~benchmark
      ~warmup
      ~length
      ~prompt
;;

let () = Command_unix.run command
