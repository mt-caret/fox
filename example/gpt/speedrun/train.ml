open! Core
open! Ox
open! Fox_core
open Speed_model
module State = Step.State

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let mean_and_release values =
  Exn.protect
    ~finally:(fun () -> Iarray.iter values ~f:Fox_jit.release)
    ~f:(fun () ->
      Iarray.fold values ~init:0. ~f:(fun sum x -> sum +. Value.to_float_exn x)
      /. Float.of_int (Iarray.length values))
;;

let run
  ~architecture
  ~tiny
  ~bias
  ~optimizer:optimizer_name
  ~record_rates
  ~cuda
  ~devices
  ~batch
  ~accumulation
  ~context
  ~steps
  ~schedule_steps
  ~gap
  ~validation
  ~seed
  ~shards
  =
  let started = now () in
  if devices < 1 then invalid_arg "Expected at least one local device";
  let per_replica ~global ~flag =
    if global % devices <> 0
    then
      raise_s
        [%message "Set the per-device count explicitly" (flag : string) (devices : int)];
    global / devices
  in
  let choose value ~small ~reference =
    Option.value value ~default:(if tiny then small else reference)
  in
  let optimizer : Step.optimizer =
    match optimizer_name with
    | "muon" -> Muon
    | "normuon" -> Normuon Polar_express
    | "normuon12" -> Normuon Newton_schulz
    | _ -> invalid_arg "Expected muon, normuon or normuon12"
  in
  let base = if tiny then Model.Config.tiny else Model.Config.reference in
  let config =
    match architecture with
    | "default" -> base
    | "dense11" -> { base with layers = 11 }
    | "seven" -> Model.Config.seven base
    | "mixed" -> Model.Config.mixed base
    | _ -> invalid_arg "Expected default, dense11, seven or mixed"
  in
  let batch = choose batch ~small:2 ~reference:64 in
  let count =
    Option.value_or_thunk accumulation ~default:(fun () ->
      if tiny then 2 else per_replica ~global:8 ~flag:"-accumulation")
  in
  let time = choose context ~small:8 ~reference:1024 in
  let steps = choose steps ~small:10 ~reference:3250 in
  let schedule_steps = Option.value schedule_steps ~default:steps in
  let gap = choose gap ~small:2 ~reference:250 in
  let validation =
    Option.value_or_thunk validation ~default:(fun () ->
      if tiny then 1 else per_replica ~global:160 ~flag:"-validation")
  in
  if List.exists [ batch; count; time; steps; gap; validation; shards ] ~f:(fun n ->
       n <= 0)
     || steps > schedule_steps
  then invalid_arg "Expected positive sizes and steps <= schedule-steps";
  if not (tiny || cuda)
  then invalid_arg "Use -cuda for the full recipe, or -tiny for a smoke test";
  let product a b =
    if a > Int.max_value / b
    then invalid_arg "Token count exceeds the OCaml integer range";
    a * b
  in
  let global_batch = product batch devices in
  let microbatch = product global_batch time in
  let tokens = product microbatch count in
  let train_tokens = product steps tokens in
  let eval_tokens = product validation microbatch in
  if time = Int.max_value then invalid_arg "Window length overflows";
  ignore (product (product count batch) (time + 1) : int);
  let data = if tiny then None else Some (Nano_data.load_fineweb ~shards) in
  Option.iter data ~f:(fun data ->
    if train_tokens >= Nano_data.length data ~split:`Train
    then invalid_arg "Increase -shards for this many training tokens";
    if eval_tokens >= Nano_data.length data ~split:`Validation
    then invalid_arg "Validation prefix is too long");
  let windows ~step ~replica ~split ~count =
    match data with
    | Some data ->
      Nano_data.batch
        ~sequential:true
        ~replicas:devices
        ~replica
        ~count
        data
        ~split
        ~batch_size:global_batch
        ~context:time
        ~seed
        ~step
    | None ->
      Tensor.Typed.I64.init_rows
        ~rows:(count * batch)
        ~columns:(time + 1)
        ~f:(fun ~row ~column ->
          let microbatch = step + (row / batch) in
          let i = (microbatch * global_batch) + (replica * batch) + (row % batch) in
          I64.of_int (((i * time) + column) % config.vocabulary))
      |> Value.of_typed_tensor
  in
  let client =
    match cuda with
    | true ->
      Openxla.Client.gpus
        ~memory_fraction:0.84
        ~preallocate:true
        ~devices:(Iarray.init devices ~f:Fn.id)
        ()
    | false -> Openxla.Client.cpus ~count:devices
  in
  printf
    "speedrun batch=%d accumulation=%d replicas=%d tokens_per_update=%d eval_tokens=%d \
     steps=%d seed=%d optimizer=%s record_rates=%b bias=%b\n\
     %!"
    batch
    count
    devices
    tokens
    eval_tokens
    steps
    seed
    optimizer_name
    record_rates
    bias;
  let state =
    let params = Model.create ~config ~seed ~bias in
    let parameters =
      Model.tree_of_t params
      |> Value_tree.flatten
      |> List.sum (module Int) ~f:(fun value ->
        Iarray.fold (Value.dims value) ~init:1 ~f:Int.( * ))
    in
    printf
      "architecture=%s mlps=%d attention=%d narrowed=%d parameters=%d\n%!"
      architecture
      config.layers
      (Model.Config.attention_count config)
      (Model.Config.narrow_count config)
      parameters;
    let init = Fox.pmap ~client (State.create ~optimizer) in
    init (Iarray.init devices ~f:(fun _ -> params))
  in
  (* Nano_data checks every token while decoding it. The tiny counter wraps at the
     vocabulary size. *)
  let evaluate = Fox.pmap ~client ~check_indices:false (Step.evaluate ~config) in
  let accumulate =
    Fox.pmap_scan
      ~client
      ~check_indices:false
      ~dispatch:`Async
      ~donate:State.leaves
      (Step.accumulate ~config ~count)
  in
  let finish =
    Fox.pmap
      ~client
      ~pack_scalars:true
      ~donate:(fun (state, _) -> State.leaves state)
      (Step.finish ~optimizer ~record_rates)
  in
  let training = ref 0. in
  let validate state ~step =
    let total = ref 0. in
    for i = 0 to validation - 1 do
      let inputs =
        Iarray.mapi state ~f:(fun replica (s : State.t) ->
          State.params s, windows ~step:i ~replica ~count:1 ~split:`Validation)
      in
      total := !total +. mean_and_release (evaluate inputs)
    done;
    let loss = !total /. Float.of_int validation in
    if not (Float.is_finite loss) then raise_s [%message "Nonfinite loss" (step : int)];
    printf
      "validation step=%d val=%.8f elapsed_s=%.6f training_s=%.6f\n%!"
      step
      loss
      (now () -. started)
      !training
  in
  let state = ref state in
  let last_log = ref 0. in
  let previous = ref 0 in
  Exn.protect
    ~finally:(fun () ->
      Iarray.iter !state ~f:(fun s -> List.iter (State.leaves s) ~f:Fox_jit.release))
    ~f:(fun () ->
      validate !state ~step:0;
      for step = 1 to steps do
        let before = now () in
        let schedule = Step.Schedule.create ~step ~steps:schedule_steps in
        let inputs =
          Iarray.mapi !state ~f:(fun replica init ->
            let inputs =
              windows ~step:((step - 1) * count) ~replica ~count ~split:`Train
              |> Value.to_tensor_exn
              |> Tensor.reshape ~dims:[: count; batch; time + 1 :]
              |> Value.of_tensor
            in
            ~init, ~inputs)
        in
        let accumulated = accumulate inputs in
        let updated =
          Iarray.map accumulated ~f:(fun (~carry, ~outputs:()) -> carry, schedule)
          |> finish
        in
        state := Iarray.map updated ~f:(fun (~state, ~loss:_) -> state);
        let loss =
          Iarray.map updated ~f:(fun (~state:_, ~loss) -> loss) |> mean_and_release
        in
        if not (Float.is_finite loss)
        then raise_s [%message "Nonfinite training loss" (step : int)];
        training := !training +. (now () -. before);
        let report = step % gap = 0 || step = steps in
        if report || step = 1 || step % 25 = 0
        then (
          let rate =
            Float.of_int ((step - !previous) * tokens) /. (!training -. !last_log)
          in
          printf
            "update step=%d loss=%.6f tokens_per_s=%.1f training_s=%.6f\n%!"
            step
            loss
            rate
            !training;
          previous := step;
          last_log := !training);
        if report then validate !state ~step
      done)
;;

let command =
  Command.basic
    ~summary:"Measure a modern decoder on consecutive FineWeb tokens"
    (let%map_open.Command architecture =
       flag
         "-architecture"
         (optional_with_default "default" string)
         ~doc:"NAME default, dense11, seven or mixed"
     and tiny = flag "-tiny" no_arg ~doc:" Run a small deterministic task"
     and bias =
       flag
         "-bias"
         no_arg
         ~doc:" Train biases for all linear layers, including the output"
     and optimizer =
       flag
         "-optimizer"
         (optional_with_default "muon" string)
         ~doc:"NAME muon (default), normuon (Polar Express) or normuon12 (Newton-Schulz)"
     and record_rates =
       flag
         "-record-rates"
         no_arg
         ~doc:" Use the NorMuon record's AdamW rates and disable auxiliary weight decay"
     and cuda = flag "-cuda" no_arg ~doc:" Use CUDA"
     and devices =
       flag "-devices" (optional_with_default 1 int) ~doc:"N Local device count"
     and batch = flag "-batch" (optional int) ~doc:"N Sequences per device and microbatch"
     and accumulation =
       flag "-accumulation" (optional int) ~doc:"N Microbatches per update"
     and context = flag "-context" (optional int) ~doc:"N Tokens in each sequence"
     and steps = flag "-steps" (optional int) ~doc:"N Number of updates"
     and schedule_steps =
       flag "-schedule-steps" (optional int) ~doc:"N Total updates for rate decay"
     and gap = flag "-gap" (optional int) ~doc:"N Updates per validation"
     and validation =
       flag "-validation" (optional int) ~doc:"N Global microbatches to score"
     and seed = flag "-seed" (optional_with_default 1337 int) ~doc:"N Initialization seed"
     and shards =
       flag "-shards" (optional_with_default 18 int) ~doc:"N Training shards"
     in
     fun () ->
       run
         ~architecture
         ~tiny
         ~bias
         ~optimizer
         ~record_rates
         ~cuda
         ~devices
         ~batch
         ~accumulation
         ~context
         ~steps
         ~schedule_steps
         ~gap
         ~validation
         ~seed
         ~shards)
;;

let () = Command_unix.run command
