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
    }
  [@@deriving fox]
end

let%fox update
  ((weights, _) as state : (State.t[@fox.spec state_spec]))
  ({ ids; targets; mask } : Batch.t)
  ((learning_rate, corrections) :
    (Value.t[@shape []]) * ((Value.t[@shape []]) * (Value.t[@shape []])))
  : (State.t[@fox.spec state_spec]) * (Value.t[@shape []])
  =
  let%fox loss (weights : Model.t) : (Value.t[@shape []]) =
    Fox_loss.Sparse.cross_entropy ~targets (Model.forward ~mask weights ids)
  in
  let loss, gradients = (Fox.grad_and_value loss [@fox]) weights in
  let gradients = Opt.clip_by_global_norm ~max_norm:1. gradients in
  Opt.adamw ~learning_rate ~weight_decay:0.1 ~corrections ~gradients state, loss
;;

let%fox evaluate
  (weights : Model.t)
  (ids : (Value.t[@shape [ batch; 64 ]]))
  (targets : (Value.t[@shape [ batch; 64 ]]))
  : (Value.t[@shape []]) * (Value.t[@shape []])
  =
  let logits = Model.forward weights ids in
  Fox_loss.Sparse.cross_entropy ~targets logits, Fox_loss.Sparse.accuracy ~targets logits
;;

let%fox predict
  (weights : Model.t)
  (ids : (Value.t[@shape [ 1; 64 ]]))
  (position : (Value.t[@shape []]))
  : (Value.t[@shape [ vocabulary ]])
  =
  let scores = Model.forward weights ids in
  Value.reshape scores ~dims:[: Model.context; -1 :]
  |> Value.gather ~dim:0 ~indices:position
;;

let leaves state = Value_tree.flatten (State.tree_of_t state)

let upload ~client state =
  let tree = State.tree_of_t state in
  let uploaded = ref [] in
  match
    Value_tree.flatten tree
    |> List.map ~f:(fun x ->
      let v = Fox_jit.device_put ~client x in
      uploaded := v :: !uploaded;
      v)
    |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
    |> State.t_of_tree
  with
  | state -> state
  | exception exn ->
    List.iter !uploaded ~f:Fox_jit.release;
    raise exn
;;

let generate ~client ~length ~seed ~prompt (corpus : Corpus.t) weights =
  if String.is_empty prompt then invalid_arg "Empty prompt";
  let predict = Fox.jit ~client ~result:`Host predict in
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

let train ~client ~steps ~stop_after ~checkpoint ~resume ~benchmark ~length ~prompt =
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
        (steps : int)
        (start : int)];
  let state = ref (upload ~client state) in
  let transfers = Fox_jit.Transfers.create () in
  let update =
    Fox.jit ~client ~transfers ~donate:(fun (state, _, _) -> leaves state) update
  in
  let evaluate = Fox.jit ~client ~result:`Host evaluate in
  let gettime = Or_error.ok_exn Core_unix.Clock.gettime in
  let timed = ref [] in
  let peak = ref 0L in
  Exn.protect
    ~finally:(fun () -> List.iter (leaves !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      if not benchmark then report evaluate ~corpus (fst !state) ~step:start;
      for i = start to stop - 1 do
        let step = i + 1 in
        let ids, targets = Corpus.train corpus ~step ~seed in
        let mask =
          Fox_random.dropout_mask
            ~rate:Model.dropout
            ~dims:[: Corpus.batch_size; Model.context; Model.width :]
            (Fox_random.fold_in (Fox_random.key (seed + 1)) step)
        in
        let batch : Batch.t = { ids; targets; mask } in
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
        let scalars =
          ( Value.of_float ~type_:Float32 rate
          , Fox_optim.corrections ~type_:Float32 ~step () )
        in
        let t0 = gettime Monotonic in
        let next, loss = update !state batch scalars in
        state := next;
        let ms = Int63.(to_float (gettime Monotonic - t0)) /. 1e6 in
        Exn.protect
          ~finally:(fun () -> Fox_jit.release loss)
          ~f:(fun () ->
            if i - start >= 20 then timed := ms :: !timed;
            Option.iter (Openxla.Client.bytes_in_use client) ~f:(fun n ->
              peak := Int64.max !peak n);
            if i = start || step = stop || step % 100 = 0
            then (
              let loss = Value.to_float_exn loss in
              if not (Float.is_finite loss) then failwith "Non-finite training loss";
              print_s
                [%message
                  "Training" (step : int) (loss : float) (ms : float) (rate : float)]))
      done;
      (match !timed with
       | [] -> ()
       | samples ->
         let samples = Array.of_list samples in
         Array.sort samples ~compare:Float.compare;
         let n = Array.length samples in
         let median_ms = (samples.((n - 1) / 2) +. samples.(n / 2)) /. 2. in
         let tokens_per_second =
           1000. *. Float.of_int (Corpus.batch_size * Model.context) /. median_ms
         in
         print_s
           [%message
             "Blocking updates"
               (n : int)
               (median_ms : float)
               (tokens_per_second : float)
               ~peak_sampled_device_bytes:(!peak : int64)
               (transfers : Fox_jit.Transfers.t)]);
      Option.iter checkpoint ~f:(fun path ->
        Fox_checkpoint.save (module State) ~path ~seed ~step:stop !state);
      if not benchmark then report evaluate ~corpus (fst !state) ~step:stop;
      if length > 0 then generate ~client ~length ~seed ~prompt corpus (fst !state))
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
  and length =
    flag "-generate" (optional_with_default 0 int) ~doc:"N Generate N characters"
  and prompt =
    flag "-prompt" (optional_with_default "ROMEO:\n" string) ~doc:"TEXT Generation prefix"
  in
  fun () ->
    let client = if cuda then Openxla.Client.gpu () else Openxla.Client.cpu () in
    train ~client ~steps ~stop_after ~checkpoint ~resume ~benchmark ~length ~prompt
;;

let () = Command_unix.run command
