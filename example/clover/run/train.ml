open! Core
open! Ox
open! Clover_training

module Precision = struct
  type t =
    | Float32
    | Bfloat16
    | Quartet
  [@@deriving enumerate, sexp]

  let model : t -> Clover_model.Precision.t = function
    | Float32 -> Float32
    | Bfloat16 -> Bfloat16
    | Quartet -> Custom (module Fox_quartet)
  ;;
end

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let describe (recipe : Recipe.t) =
  let parameters = Clover_model.Config.parameters recipe.config in
  let tokens_per_update = Recipe.tokens_per_update recipe in
  let total_tokens = recipe.updates * tokens_per_update in
  print_s
    [%message
      "CloverLM"
        (recipe : Recipe.t)
        (parameters : int)
        (tokens_per_update : int)
        (total_tokens : int)]
;;

let loop
  ~(recipe : Recipe.t)
  ~primary
  ~start
  ~steps
  ~checkpoint
  ({ train_step; validation_loss; save } : Step.t)
  =
  let validate step =
    let loss = validation_loss () in
    if primary then print_s [%message "validation" (step : int) (loss : float)]
  in
  validate start;
  let elapsed = ref 0. in
  let last_report = ref start in
  for step = start + 1 to steps do
    let began = now () in
    let loss = train_step () in
    elapsed := !elapsed +. (now () -. began);
    let report = step % recipe.validate_every = 0 || step = steps in
    if primary && (step = start + 1 || report)
    then (
      let learning_rate = Recipe.learning_rate recipe ~step in
      let tokens = (step - !last_report) * Recipe.tokens_per_update recipe in
      let tokens_per_second = Float.of_int tokens /. !elapsed in
      print_s
        [%message
          "train"
            (step : int)
            (loss : float)
            (learning_rate : float)
            (tokens_per_second : float)];
      last_report := step;
      elapsed := 0.);
    if report then validate step;
    if step % recipe.save_every = 0 || step = steps
    then Option.iter checkpoint ~f:(fun path -> save ~path)
  done
;;

let train
  ~client
  ~device_init
  ~recipe
  ~data
  ~precision
  ~fused_attention
  ~online_loss
  ~remat
  ~scan
  ~shard_optimizer
  ~seed
  ~resume
  ~steps
  ~checkpoint
  =
  let replicas = Openxla.Client.device_count client in
  let microbatches = Recipe.accumulation recipe ~replicas in
  let primary = Openxla.Client.process_index client = 0 in
  let device_init = device_init && Option.is_none resume in
  if primary
  then (
    describe recipe;
    let device = Openxla.Client.device_kind client in
    print_s
      [%message
        (device : string)
          (replicas : int)
          (microbatches : int)
          (precision : Precision.t)
          (fused_attention : bool)
          (online_loss : bool)
          (scan : bool)
          (device_init : bool)
          ~resuming:(Option.is_some resume : bool)
          (remat : bool)
          (shard_optimizer : bool)]);
  let execution : Clover_model.Execution.t =
    { precision = Precision.model precision; fused_attention; checkpoint = remat }
  in
  let ~step:start, ~seed, ~initialization =
    match resume with
    | None ->
      let initialization =
        if device_init
        then Step.On_device { scan }
        else Step.Host (Step.initial ~recipe ~seed ~scan)
      in
      ~step:0, ~seed, ~initialization
    | Some path ->
      let like = Step.initial ~recipe ~seed ~scan in
      let ~step, ~seed, ~state =
        Fox_checkpoint.load_exn (module Step.State) ~path ~like
      in
      ~step, ~seed, ~initialization:(Step.Host state)
  in
  if start > steps then invalid_arg "-steps precedes the saved update";
  let int = Int64.of_int in
  let flag x = int (Bool.to_int x) in
  Training_launch.check_worker_settings
    ~client
    [: "context", int recipe.config.context
     ; "heads", int recipe.config.heads
     ; "kv_heads", int recipe.config.kv_heads
     ; "depth", int recipe.config.depth
     ; "layers", int recipe.config.layers
     ; "scan", flag scan
     ; "vocabulary", int recipe.config.vocabulary
     ; "train_tokens", int (Climbmix.length data ~split:`Train)
     ; "validation_tokens", int (Climbmix.length data ~split:`Validation)
     ; "batch_size", int recipe.batch_size
     ; "microbatches", int microbatches
     ; ( "precision"
       , match precision with
         | Float32 -> 0L
         | Bfloat16 -> 1L
         | Quartet -> 2L )
     ; "fused_attention", flag fused_attention
     ; "online_loss", flag online_loss
     ; "remat", flag remat
     ; "shard_optimizer", flag shard_optimizer
     ; "device_init", flag device_init
     ; "resuming", flag (Option.is_some resume)
     ; "seed", int seed
     ; "start", int start
     ; "steps", int steps
     ; "checkpoint", flag (Option.is_some checkpoint)
    :];
  Step.with_trainer
    ~client
    ~recipe
    ~execution
    ~online_loss
    ~shard_optimizer
    ~data
    ~seed
    ~start
    initialization
    ~f:(loop ~recipe ~primary ~start ~steps ~checkpoint)
;;

let command =
  Command.basic
    ~summary:"Train CloverLM on ClimbMix or a periodic test stream"
    (let%map_open.Command preset =
       flag
         "-preset"
         (optional_with_default
            Recipe.Preset.Tiny
            (Arg_type.enumerated_sexpable ~case_sensitive:false (module Recipe.Preset)))
         ~doc:"NAME Model and training schedule (default tiny)"
     and describe_only =
       flag "-describe" no_arg ~doc:" Show the recipe without allocating weights"
     and data =
       flag "-data" (optional string) ~doc:"DIR Read TokenMonster train.bin and val.bin"
     and steps =
       flag "-steps" (optional int) ~doc:"N Stop after this many total optimizer updates"
     and batch_size =
       flag "-batch-size" (optional int) ~doc:"N Sequences per global update"
     and micro_batch_size =
       flag
         "-micro-batch-size"
         (optional int)
         ~doc:"N Sequences per device per forward pass"
     and seed =
       flag "-seed" (optional int) ~doc:"N Model and projection seed (default 42)"
     and precision =
       flag
         "-precision"
         (optional
            (Arg_type.enumerated_sexpable ~case_sensitive:false (module Precision)))
         ~doc:
           "TYPE Float32, Bfloat16 or Quartet (default Float32 on tiny, Bfloat16 \
            otherwise)"
     and cuda = flag "-cuda" no_arg ~doc:" Train on the first visible GPU"
     and devices =
       flag
         "-devices"
         (optional (Arg_type.comma_separated int))
         ~doc:"IDS Local GPUs, e.g. 0,1"
     and distributed = Training_launch.distributed
     and memory_fraction =
       flag
         "-memory-fraction"
         (optional float)
         ~doc:"FRACTION Limit the XLA GPU allocator"
     and fused_attention =
       flag "-fused-attention" no_arg ~doc:" Use cuDNN causal attention with Bfloat16"
     and online_loss =
       flag
         "-online-loss"
         no_arg
         ~doc:" Use the CUDA online cross-entropy kernel with Bfloat16"
     and scan = flag "-scan" no_arg ~doc:" Stage the stacked layers as a loop"
     and remat = flag "-remat" no_arg ~doc:" Recompute each block during backpropagation"
     and device_init =
       flag
         "-device-init"
         no_arg
         ~doc:" Initialize new weights and Adam state on the device"
     and shard_optimizer =
       flag "-shard-optimizer" no_arg ~doc:" Distribute the Adam moments over replicas"
     and checkpoint =
       flag
         "-checkpoint"
         (optional string)
         ~doc:"FILE Save optimizer and parameters periodically and at the end"
     and resume =
       flag "-resume" (optional string) ~doc:"FILE Continue a Fox training checkpoint"
     in
     fun () ->
       let recipe =
         Recipe.create
           ?batch_size
           ?micro_batch_size
           ~climbmix:(Option.is_some data)
           preset
       in
       match describe_only with
       | true -> describe recipe
       | false ->
         let steps = Option.value steps ~default:recipe.updates in
         if steps < 1 || steps > recipe.updates
         then invalid_arg "-steps is outside the schedule";
         if Option.is_some seed && Option.is_some resume
         then invalid_arg "-resume restores the seed. Omit -seed";
         let seed = Option.value seed ~default:42 in
         let data =
           match data, preset with
           | Some directory, _ -> Climbmix.load ~directory
           | None, Reference -> invalid_arg "The reference run needs -data"
           | None, (Tiny | Probe | Scaled) ->
             Climbmix.synthetic ~vocabulary:recipe.config.vocabulary
         in
         let cuda = cuda || distributed || Option.is_some devices in
         let precision =
           match precision, preset with
           | Some precision, _ -> precision
           | None, Tiny -> Precision.Float32
           | None, (Probe | Scaled | Reference) -> Precision.Bfloat16
         in
         (match precision, preset with
          | Float32, _ when fused_attention || online_loss ->
            invalid_arg "The fused kernels require -precision bfloat16 or quartet"
          | Quartet, Tiny ->
            invalid_arg
              "Quartet needs 128-wide projections. Use -preset probe, scaled or reference"
          | (Float32 | Bfloat16), _ | Quartet, (Probe | Scaled | Reference) -> ());
         if (fused_attention || online_loss || Option.is_some memory_fraction) && not cuda
         then invalid_arg "The requested GPU options require CUDA";
         let devices = Option.map devices ~f:Iarray.of_list in
         let client =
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
         Exn.protect
           ~finally:(fun () -> Openxla.Client.shutdown client)
           ~f:(fun () ->
             train
               ~client
               ~device_init
               ~recipe
               ~data
               ~precision
               ~fused_attention
               ~online_loss
               ~remat
               ~scan
               ~shard_optimizer
               ~seed
               ~resume
               ~steps
               ~checkpoint))
;;

let () = Command_unix.run command
