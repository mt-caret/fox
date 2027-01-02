open! Core
open! Ox
open! Fox_core
open! Nano_model
open! Nano_step

let leaves state = Value_tree.flatten (State.tree_of_t state)

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let read_loss loss ~f =
  Exn.protect
    ~finally:(fun () -> Fox_jit.release loss)
    ~f:(fun () ->
      Tensor.Typed.iter (Value.to_typed_tensor_exn Float32 loss) ~f:(fun value ->
        let value = Float32.to_float value in
        if not (Float.is_finite value) then failwith "Non-finite cross entropy";
        f value))
;;

module Tail_snapshot = struct
  type t =
    { first_update : Value.t [@shape []]
    ; weights : Network.t
    }
  [@@deriving fox]

  let create ~first_update weights =
    let first_update =
      Tensor.of_lit Int64 (Int64.of_int first_update) |> Value.of_tensor
    in
    { first_update; weights }
  ;;
end

module With_tail = Treeable.Tuple2 (State) (Tail_snapshot)

let load ~path ~like ~tail_start =
  match Fox_checkpoint.load (module State) ~path ~like with
  | Ok (~step, ~seed, ~state) ->
    Option.iter tail_start ~f:(fun first_update ->
      if step >= first_update
      then invalid_arg "-tail-start must follow the saved step of a plain checkpoint");
    ~step, ~seed, ~state, ~average:None
  | Error error ->
    let first_update =
      match tail_start with
      | None -> Error.raise error
      | Some first_update -> first_update
    in
    let like = like, Tail_snapshot.create ~first_update (State.params like) in
    let ~step, ~seed, ~state:(state, saved) =
      Fox_checkpoint.load_exn (module With_tail) ~path ~like
    in
    let saved_start =
      Tensor.get_exn Int64 (Value.to_tensor_exn saved.first_update) [::]
    in
    if not (Int64.equal saved_start (Int64.of_int first_update))
    then invalid_arg "-tail-start differs from the saved schedule";
    ~step, ~seed, ~state, ~average:(Some saved.weights)
;;

let train
  ~cuda
  ~devices
  ~distributed
  ~memory_fraction
  ~shard_optimizer
  ~bf16
  ~openwebtext
  ~fineweb_shards
  ~sequential
  ~schedule_steps
  ~warmup_steps
  ~peak_lr
  ~muon_lr
  ~fused_attention
  ~fused_layer_norm
  ~bf16_residual
  ~tanh_gelu
  ~online_loss
  ~sampled_classes
  ~sampled_updates
  ~steps
  ~tail_start
  ~log_interval
  ~batch_size
  ~microbatches
  ~updates_per_call
  ~eval_batches_per_call
  ~eval_iters
  ~eval_interval
  ~seed
  ~checkpoint
  ~resume
  ~eval_only
  =
  if shard_optimizer && Option.is_some muon_lr
  then invalid_arg "-muon-lr requires full matrices and cannot use -shard-optimizer";
  let preset =
    match openwebtext, fineweb_shards with
    | None, None -> Preset.Shakespeare
    | Some _, None | None, Some _ -> Preset.Gpt2
    | Some _, Some _ -> invalid_arg "Choose one of -tokens and -fineweb-shards"
  in
  let preset =
    match preset, schedule_steps, warmup_steps, peak_lr with
    | (Shakespeare | Gpt2 | Gpt2_short _), None, None, None -> preset
    | Gpt2, Some steps, warmup, peak ->
      let warmup_steps = Option.value warmup ~default:(steps / 50) in
      let peak = Option.value peak ~default:(Preset.peak Gpt2) in
      if steps < 2 || warmup_steps < 0 || warmup_steps >= steps - 1
      then
        invalid_arg
          "A short schedule needs a nonnegative warmup and at least two more updates";
      if not (Float.is_finite peak && Float.(peak > 0.))
      then invalid_arg "Expected a finite positive -peak-lr";
      Gpt2_short { steps; warmup_steps; peak }
    | Gpt2, None, _, _ | (Shakespeare | Gpt2_short _), _, _, _ ->
      invalid_arg "Schedule overrides require GPT-2 tokens and -schedule-steps"
  in
  let choose override ~shakespeare ~gpt2 =
    let default =
      match preset with
      | Shakespeare -> shakespeare
      | Gpt2 | Gpt2_short _ -> gpt2
    in
    Option.value override ~default
  in
  Option.iter tail_start ~f:(fun first_update ->
    if first_update < 1 then invalid_arg "-tail-start must be a positive update number");
  let steps = Option.value steps ~default:(Preset.steps preset) in
  let batch_size = choose batch_size ~shakespeare:64 ~gpt2:12 in
  let microbatches = choose microbatches ~shakespeare:1 ~gpt2:40 in
  let eval_interval = choose eval_interval ~shakespeare:250 ~gpt2:1000 in
  let log_interval = choose log_interval ~shakespeare:50 ~gpt2:10 in
  if List.exists
       [ steps
       ; batch_size
       ; microbatches
       ; updates_per_call
       ; eval_batches_per_call
       ; eval_iters
       ; eval_interval
       ; log_interval
       ]
       ~f:(fun x -> x <= 0)
  then invalid_arg "Step, batch, logging and evaluation counts must be positive";
  if updates_per_call > 1 && microbatches <> 1
  then invalid_arg "-updates-per-call requires one microbatch per update";
  if eval_only && Option.is_none resume then invalid_arg "-eval-only requires -resume";
  if eval_only && Option.is_some checkpoint
  then invalid_arg "-eval-only cannot save a checkpoint";
  let cuda = cuda || Option.is_some devices || distributed in
  if Option.is_some memory_fraction && not cuda
  then invalid_arg "-memory-fraction requires a GPU";
  if fused_attention && not (cuda && bf16)
  then invalid_arg "-fused-attention requires -cuda and Bfloat16 products";
  if bf16_residual && not bf16
  then invalid_arg "-bf16-residual requires Bfloat16 products";
  if fused_layer_norm && not (cuda && bf16)
  then invalid_arg "-fused-layer-norm requires -cuda and Bfloat16 products";
  if online_loss && not (cuda && bf16)
  then invalid_arg "-online-loss requires -cuda and Bfloat16 products";
  let started = now () in
  let client =
    let devices = Option.map devices ~f:Iarray.of_list in
    if distributed
    then Openxla.Client.distributed_gpus_from_env ?devices ?memory_fraction ()
    else if cuda
    then
      Openxla.Client.gpus
        ~devices:(Option.value devices ~default:[: 0 :])
        ?memory_fraction
        ()
    else Openxla.Client.cpu ()
  in
  let replicas = Openxla.Client.device_count client in
  let primary = Openxla.Client.process_index client = 0 in
  if batch_size % replicas <> 0
  then
    raise_s
      [%message
        "-batch-size must be divisible by the number of replicas"
          (batch_size : int)
          (replicas : int)];
  let data =
    match fineweb_shards, openwebtext with
    | Some shards, _ -> Nano_data.load_fineweb ~shards
    | None, Some directory -> Nano_data.load_tokens ~directory
    | None, None -> Nano_data.load_shakespeare ()
  in
  let vocabulary = Nano_data.vocabulary data in
  let config : Network.Config.t =
    match preset with
    | Gpt2 | Gpt2_short _ ->
      { context = 1024
      ; width = 768
      ; heads = 12
      ; layers = 12
      ; dropout = 0.
      ; fused_attention
      ; fused_layer_norm
      ; bf16_residual
      ; tanh_gelu
      ; online_loss
      ; vocabulary
      }
    | Shakespeare ->
      { context = 256
      ; width = 384
      ; heads = 6
      ; layers = 6
      ; dropout = 0.2
      ; fused_attention
      ; fused_layer_norm
      ; bf16_residual
      ; tanh_gelu
      ; online_loss
      ; vocabulary
      }
  in
  let train_tokens = Nano_data.length data ~split:`Train in
  let validation_tokens = Nano_data.length data ~split:`Validation in
  if sequential
  then (
    let available n = (n - 1) / config.context / batch_size in
    let max_steps = available train_tokens / microbatches in
    let max_eval_iters = available (Int.min train_tokens validation_tokens) in
    if ((not eval_only) && steps > max_steps) || eval_iters > max_eval_iters
    then
      raise_s
        [%message
          "Not enough tokens for a sequential run"
            (max_steps : int)
            (max_eval_iters : int)]);
  let sampling =
    match sampled_classes, sampled_updates with
    | None, None -> None
    | Some classes, Some through_step
      when classes > 0 && classes < vocabulary && through_step > 0 ->
      (* A worker must never reject an overflow after its peers have entered a collective.
         Bound the distinct targets by all local positions. *)
      if distributed && batch_size / replicas > classes / config.context
      then
        invalid_arg
          "Distributed sampled softmax needs at least one class per local prediction";
      Some { classes; through_step }
    | Some _, _ | None, Some _ ->
      invalid_arg
        "Supply positive -sampled-classes and -sampled-updates together, with fewer \
         classes than the vocabulary"
  in
  let tokens_per_update = batch_size * microbatches * config.context in
  let params = Network.create ~config ~seed in
  let parameters =
    Network.tree_of_t params
    |> Value_tree.flatten
    |> List.sum (module Int) ~f:(fun x -> Tensor.length (Value.to_tensor_exn x))
  in
  let initial = init ?muon_lr params in
  let ~step:start, ~seed, ~state, ~average =
    match resume with
    | None -> ~step:0, ~seed, ~state:initial, ~average:None
    | Some path -> load ~path ~like:initial ~tail_start
  in
  let steps = if eval_only then start else steps in
  if start > steps then invalid_arg "-steps is earlier than the saved update";
  if distributed
  then (
    let int = Int64.of_int in
    let flag b = int (Bool.to_int b) in
    Training_launch.check_worker_settings
      ~client
      [: "version", 5L
       ; "muon_lr", Int64.bits_of_float (Option.value muon_lr ~default:0.)
       ; "tail_start", int (Option.value tail_start ~default:0)
       ; ( "preset"
         , match preset with
           | Shakespeare -> 0L
           | Gpt2 -> 1L
           | Gpt2_short _ -> 2L )
       ; "schedule_steps", int (Preset.steps preset)
       ; "warmup_steps", int (Preset.warmup_steps preset)
       ; "peak_lr", Int64.bits_of_float (Preset.peak preset)
       ; "context", int config.context
       ; "width", int config.width
       ; "layers", int config.layers
       ; "heads", int config.heads
       ; "vocabulary", int vocabulary
       ; "dropout", Int64.bits_of_float config.dropout
       ; "bf16", flag bf16
       ; "fused_attention", flag fused_attention
       ; "fused_layer_norm", flag fused_layer_norm
       ; "bf16_residual", flag bf16_residual
       ; "tanh_gelu", flag tanh_gelu
       ; "online_loss", flag online_loss
       ; "sequential", flag sequential
       ; "fineweb_shards", int (Option.value fineweb_shards ~default:0)
       ; "sampled_classes", int (Option.value sampled_classes ~default:0)
       ; "sampled_updates", int (Option.value sampled_updates ~default:0)
       ; "batch_size", int batch_size
       ; "microbatches", int microbatches
       ; "train_tokens", int train_tokens
       ; "validation_tokens", int validation_tokens
       ; "seed", int seed
       ; "resume", flag (Option.is_some resume)
       ; "shard_optimizer", flag shard_optimizer
       ; "checkpoint", flag (Option.is_some checkpoint)
       ; "start", int start
       ; "steps", int steps
       ; "eval_only", flag eval_only
       ; "eval_interval", int eval_interval
       ; "eval_iters", int eval_iters
       ; "updates_per_call", int updates_per_call
       ; "eval_batches_per_call", int eval_batches_per_call
       ; "log_interval", int log_interval
      :]);
  if primary
  then
    print_s
      [%message
        "nanoGPT"
          (preset : Preset.t)
          (muon_lr : (float option[@sexp.option]))
          (tail_start : (int option[@sexp.option]))
          (config : Network.Config.t)
          (sequential : bool)
          (fineweb_shards : (int option[@sexp.option]))
          (train_tokens : int)
          (validation_tokens : int)
          (parameters : int)
          (seed : int)
          ~device:(Openxla.Client.device_kind client : string)
          (memory_fraction : (float option[@sexp.option]))
          (replicas : int)
          ~local_replicas:(Openxla.Client.local_device_count client : int)
          (distributed : bool)
          (shard_optimizer : bool)
          (bf16 : bool)
          (batch_size : int)
          (microbatches : int)
          (sampling : (sampling option[@sexp.option]))
          (updates_per_call : int)
          (eval_batches_per_call : int)
          (tokens_per_update : int)
          (start : int)
          (steps : int)
          (log_interval : int)
          (eval_interval : int)
          (eval_iters : int)];
  let state = ref (State.upload ~client ~shard_optimizer state) in
  let tail =
    Option.map tail_start ~f:(fun first_update ->
      Tail.create ~client ~first_update ~initial:average)
  in
  let tail_weights () = Option.bind tail ~f:Tail.weights in
  let batch ~count ~seed ~split ~step ~replica =
    Nano_data.batch
      ~sequential
      ~count
      ~replicas
      ~replica
      data
      ~context:config.context
      ~batch_size
      ~seed
      ~split
      ~step
  in
  (* [Nano_data.batch] constructs the alphabet or checks every sampled GPT-2 ID, including
     the final target. The embedding and loss use the same vocabulary. A second check
     would copy and scan these windows again or wait for a device flag. *)
  let check_indices = false in
  let evaluate = make_evaluate ~client ~config ~bf16 ~check_indices in
  let pending = Queue.create () in
  let consume () =
    let ~loss, ~f = Queue.dequeue_exn pending in
    read_loss loss ~f
  in
  let submit loss ~f =
    Queue.enqueue pending (~loss, ~f);
    if Queue.length pending >= 2 then consume ()
  in
  let drain () =
    while not (Queue.is_empty pending) do
      consume ()
    done
  in
  let estimate weights split ~round =
    let total = ref 0. in
    let batch = batch ~seed:(seed + 2) ~split in
    for i = 0 to (eval_iters - 1) / eval_batches_per_call do
      let offset = i * eval_batches_per_call in
      let first = if sequential then offset else (round * eval_iters) + offset in
      let count = Int.min eval_batches_per_call (eval_iters - offset) in
      let windows = batch ~step:first ~count in
      submit (evaluate weights ~batch:windows) ~f:(fun loss ->
        total := !total +. (loss *. Float.of_int count))
    done;
    drain ();
    !total /. Float.of_int eval_iters
  in
  let training_s = ref 0. in
  let best = ref Float.infinity in
  (* Every worker must enter checkpoint collectives together. Use process zero's
     validation score for that decision and report save failures before continuing. *)
  let exchange =
    let%fox collect ~(replicas : (int[@static])) (x : (Value.t[@shape []]))
      : (Value.t[@shape [ replicas ]])
      =
      Fox.Parallel.all_gather x
    in
    let run = Fox.pmap ~client ~result:`Host (collect ~replicas) in
    fun x ->
      let inputs =
        Iarray.init (Openxla.Client.local_device_count client) ~f:(fun _ -> x)
      in
      Value.to_tensor_exn (run inputs).:(0)
  in
  let for_checkpoint = State.for_checkpoint ~client ~shard_optimizer in
  let save path ~step =
    (* If gathering a moment fails, let the launcher stop the job. An error exchange here
       could otherwise meet a peer still gathering that moment. *)
    let snapshot = for_checkpoint !state in
    let result =
      Or_error.try_with (fun () ->
        Option.iter snapshot ~f:(fun state ->
          match tail_start, tail_weights () with
          | Some first_update, Some weights ->
            let average = Tail_snapshot.create ~first_update weights.:(0) in
            Fox_checkpoint.save (module With_tail) ~path ~step ~seed (state, average)
          | _ -> Fox_checkpoint.save (module State) ~path ~step ~seed state))
    in
    let failed =
      if not distributed
      then false
      else (
        let errors =
          exchange (Value.of_tensor (Tensor.of_lit Bool (Result.is_error result)))
        in
        Iarray.init replicas ~f:(fun i -> Tensor.get_exn Bool errors [: i :])
        |> Iarray.exists ~f:Fn.id)
    in
    Or_error.ok_exn result;
    if failed then failwith "nanoGPT: another worker failed to save the checkpoint"
  in
  let validate ~step =
    let round = Int.round_up step ~to_multiple_of:eval_interval / eval_interval in
    let weights =
      match tail_weights () with
      | Some weights -> weights
      | None -> Iarray.map !state ~f:State.params
    in
    let train = estimate weights `Train ~round in
    let validation = estimate weights `Validation ~round in
    let validation =
      if distributed
      then Tensor.get_exn Float (exchange (Value.of_float validation)) [: 0 :]
      else validation
    in
    let elapsed = now () -. started in
    if primary
    then
      printf
        "validation step=%d train=%.8f val=%.8f elapsed_s=%.6f training_s=%.6f\n%!"
        step
        train
        validation
        elapsed
        !training_s;
    if Float.(validation < !best)
    then (
      best := validation;
      if step > start then Option.iter checkpoint ~f:(save ~step))
  in
  Exn.protect
    ~finally:(fun () ->
      Option.iter tail ~f:Tail.release;
      Queue.iter pending ~f:(fun (~loss, ~f:_) -> Fox_jit.release loss);
      Iarray.iter !state ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release))
    ~f:(fun () ->
      validate ~step:start;
      let origin = ref (now ()) in
      if start < steps
      then (
        let train_batch ~step ~replica =
          (* Update callbacks are one-based, the sequential sampler is zero-based. *)
          let step = if sequential then step - 1 else step in
          batch ~count:1 ~seed ~split:`Train ~step ~replica
        in
        let train update =
          let previous = ref start in
          let last = ref 0. in
          let record loss = last := loss in
          let completed = ref start in
          while !completed < steps do
            let before interval = interval - (!completed % interval) in
            let count =
              Int.min
                (steps - !completed)
                (Int.min
                   updates_per_call
                   (Int.min (before log_interval) (before eval_interval)))
            in
            let count =
              match tail with
              | None -> count
              | Some tail -> Tail.limit tail ~completed:!completed ~count
            in
            let count =
              match sampling with
              | Some { through_step; _ } when !completed < through_step ->
                Int.min count (through_step - !completed)
              | Some _ | None -> count
            in
            let first_step = !completed + 1 in
            let step = !completed + count in
            let ~state:next, ~loss = update !state ~first_step ~count in
            completed := step;
            state := next;
            submit loss ~f:record;
            Option.iter tail ~f:(fun tail -> Tail.observe tail next ~step);
            let report = step % eval_interval = 0 || step = steps in
            if first_step = start + 1 || step % log_interval = 0 || report
            then (
              drain ();
              Option.iter tail ~f:Tail.await;
              let seconds = now () -. !origin in
              training_s := !training_s +. seconds;
              let tokens = (step - !previous) * tokens_per_update in
              if primary
              then
                printf
                  "update step=%d loss=%.6f tokens_per_s=%.1f training_s=%.6f\n%!"
                  step
                  !last
                  (Float.of_int tokens /. seconds)
                  !training_s;
              previous := step;
              if report then validate ~step;
              origin := now ())
          done
        in
        if updates_per_call = 1
        then
          with_update
            ?muon_lr
            ?sampling
            ~check_indices
            ~shard_optimizer
            ~preset
            ~client
            ~config
            ~bf16
            ~microbatches
            ~seed
            ~batch:train_batch
            ~initial:!state
            ~f:(fun ~update ->
              train (fun states ~first_step ~count:_ -> update states ~step:first_step))
            ()
        else
          train
            (make_updates
               ?muon_lr
               ?sampling
               ~check_indices
               ~shard_optimizer
               ~preset
               ~client
               ~config
               ~bf16
               ~seed
               ~batch:train_batch
               ()));
      if primary
      then printf "best_validation=%.8f elapsed_s=%.6f\n%!" !best (now () -. started));
  Openxla.Client.shutdown client
;;

let command =
  Command.basic
    ~summary:"Train nanoGPT on Tiny Shakespeare or GPT-2 tokens"
    (let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use GPU 0"
     and devices =
       flag
         "-devices"
         (optional (Arg_type.comma_separated int))
         ~doc:"IDS Local GPUs, e.g. 0,1 (all assigned GPUs with -distributed)"
     and distributed = Training_launch.distributed
     and memory_fraction =
       flag
         "-memory-fraction"
         (optional float)
         ~doc:"FRACTION Limit XLA to this share of each GPU's memory (0 < f <= 1)"
     and shard_optimizer =
       flag "-shard-optimizer" no_arg ~doc:" Divide AdamW moments across replicas"
     and fused_attention =
       flag "-fused-attention" no_arg ~doc:" Use fused causal attention on CUDA"
     and fused_layer_norm =
       flag "-fused-layer-norm" no_arg ~doc:" Use fused layer normalization on CUDA"
     and bf16_residual =
       flag "-bf16-residual" no_arg ~doc:" Keep the residual stream in Bfloat16"
     and tanh_gelu =
       flag "-tanh-gelu" no_arg ~doc:" Use the tanh approximation to GELU in the MLP"
     and sampled_classes =
       flag
         "-sampled-classes"
         (optional int)
         ~doc:"N Train on N classes per local microbatch"
     and sampled_updates =
       flag
         "-sampled-updates"
         (optional int)
         ~doc:"N Use sampled softmax through update N, validate on all classes"
     and online_loss =
       flag "-online-loss" no_arg ~doc:" Normalize large vocabularies online on CUDA"
     and float32 = flag "-float32" no_arg ~doc:" Use Float32 products"
     and openwebtext =
       flag
         "-openwebtext"
         ~aliases:[ "-tokens" ]
         (optional string)
         ~doc:"DIR Use GPT-2 (124M) with train.bin and val.bin"
     and fineweb_shards =
       flag
         "-fineweb-shards"
         (optional int)
         ~doc:
           "N Download N FineWeb training shards and one for validation (about 200 MB \
            each)"
     and sequential =
       flag
         "-sequential"
         no_arg
         ~doc:" Read nonrepeating targets in order and evaluate a fixed prefix"
     and schedule_steps =
       flag
         "-schedule-steps"
         (optional int)
         ~doc:"N Set a short GPT-2 cosine schedule ending at update N"
     and warmup_steps =
       flag
         "-warmup-steps"
         (optional int)
         ~doc:"N Warm up for N updates (default 2% of the short schedule)"
     and peak_lr =
       flag
         "-peak-lr"
         (optional float)
         ~doc:"R Peak GPT-2 learning rate for the short schedule (default 0.0006)"
     and muon_lr =
       flag
         "-muon-lr"
         (optional float)
         ~doc:"R Optimize hidden matrices with Muon at peak rate R"
     and log_interval =
       flag "-log-interval" (optional int) ~doc:"N Updates between training reports"
     and steps =
       flag
         "-steps"
         (optional int)
         ~doc:"N Stop after N updates without changing the schedule"
     and tail_start =
       flag
         "-tail-start"
         (optional int)
         ~doc:"N Start validation weight averaging after update N"
     and batch_size =
       flag "-batch-size" (optional int) ~doc:"N Global windows per microbatch"
     and microbatches =
       flag
         "-gradient-accumulation-steps"
         (optional int)
         ~doc:"N Microbatches per optimizer update"
     and updates_per_call =
       flag
         "-updates-per-call"
         (optional_with_default 1 int)
         ~doc:"N Run up to N optimizer updates in one device loop"
     and eval_batches_per_call =
       flag
         "-eval-batches-per-call"
         (optional_with_default 1 int)
         ~doc:"N Group up to N evaluation batches for each forward pass"
     and eval_interval =
       flag "-eval-interval" (optional int) ~doc:"N Steps between evaluations"
     and eval_iters =
       flag "-eval-iters" (optional_with_default 200 int) ~doc:"N Batches per split"
     and seed =
       flag
         "-seed"
         (optional_with_default 1337 int)
         ~doc:"N Initialization and sampling seed"
     and resume =
       flag
         "-resume"
         (optional string)
         ~doc:"PATH Restore parameters, moments, step and seed"
     and eval_only =
       flag "-eval-only" no_arg ~doc:" Evaluate a restored checkpoint without training"
     and checkpoint = flag "-checkpoint" (optional string) ~doc:"PATH Save best state" in
     fun () ->
       train
         ~cuda
         ~devices
         ~distributed
         ~memory_fraction
         ~shard_optimizer
         ~bf16:(not float32)
         ~openwebtext
         ~fineweb_shards
         ~sequential
         ~schedule_steps
         ~warmup_steps
         ~peak_lr
         ~muon_lr
         ~log_interval
         ~fused_attention
         ~fused_layer_norm
         ~bf16_residual
         ~tanh_gelu
         ~online_loss
         ~sampled_classes
         ~sampled_updates
         ~steps
         ~tail_start
         ~batch_size
         ~microbatches
         ~updates_per_call
         ~eval_batches_per_call
         ~eval_iters
         ~eval_interval
         ~seed
         ~checkpoint
         ~resume
         ~eval_only)
;;

let () = Command_unix.run command
