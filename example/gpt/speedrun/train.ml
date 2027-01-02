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

module Fp8_mode = struct
  type t =
    | Ste
    | Full
  [@@deriving enumerate, equal]

  let to_string = function
    | Ste -> "ste"
    | Full -> "full"
  ;;

  let describe = Option.value_map ~default:"off" ~f:to_string
end

module Tail = struct
  type t =
    { first : int
    ; mutable weights : Tail_average.t iarray option
    ; sample :
        previous:Tail_average.t iarray option
        -> current:Tail_average.t iarray
        -> Tail_average.t iarray
    }

  let create ~client ~first =
    let snapshot = Fox.pmap ~client Tail_average.snapshot in
    let update =
      Fox.pmap
        ~client
        ~donate:(fun (~previous, ~current:_) -> Tail_average.leaves previous)
        Tail_average.update
    in
    let sample ~previous ~current =
      match previous with
      | None -> snapshot current
      | Some previous ->
        Iarray.map2_exn previous current ~f:(fun previous current -> ~previous, ~current)
        |> update
    in
    { first; weights = None; sample }
  ;;

  let projections state = State.params state |> Tail_average.of_model

  let observe t states ~step =
    if step >= t.first && (step - t.first) % 4 = 0
    then (
      let current = Iarray.map states ~f:projections in
      t.weights <- Some (t.sample ~previous:t.weights ~current))
  ;;

  let release weights =
    Iarray.iter weights ~f:(fun x -> List.iter (Tail_average.leaves x) ~f:Fox_jit.release)
  ;;

  let with_final t ~client states ~f =
    Option.iter t.weights ~f:(fun average ->
      let inputs =
        Iarray.map2_exn average states ~f:(fun average state ->
          ~average, ~current:(projections state))
      in
      let finish =
        Fox.pmap
          ~client
          ~donate:(fun (~average, ~current:_) -> Tail_average.leaves average)
          Tail_average.finish
      in
      let weights = finish inputs in
      t.weights <- None;
      Exn.protect
        ~finally:(fun () -> release weights)
        ~f:(fun () ->
          Iarray.map2_exn states weights ~f:(fun state weights ->
            Tail_average.replace (State.params state) weights)
          |> f))
  ;;
end

let run
  ~architecture
  ~mlp_factor
  ~value_embeddings
  ~narrow_window
  ~ngram_rows
  ~ngram_width
  ~ngram_normal
  ~ngram_rate
  ~ngram_prefetch
  ~ngram_host
  ~compact_mlps
  ~compact_factor
  ~width
  ~tiny
  ~bias
  ~copy_head
  ~copy_rows
  ~copy_tail
  ~fp8_head
  ~fp8_qkv
  ~fp8_project
  ~fp8_mlp
  ~fp8_up
  ~fp8_down
  ~fp8_dscale
  ~fp8_updates
  ~unbounded_down
  ~lagged
  ~optimizer:optimizer_name
  ~momentum
  ~record_rates
  ~head_rate
  ~longer_head_memory
  ~tie_steps
  ~shard_local
  ~prefetch
  ~validation_f32
  ~sampling
  ~score_suffix
  ~score_overlap
  ~tail_window
  ~sampled_classes
  ~sample_groups
  ~sampled_updates
  ~sampled_stages
  ~cuda
  ~memory_fraction
  ~devices
  ~batch
  ~accumulation
  ~stages
  ~context
  ~steps
  ~schedule_steps
  ~mtp_schedule_steps
  ~gap
  ~validation
  ~validation_context
  ~late_validation
  ~seed
  ~shards
  =
  let started = now () in
  if score_suffix && not validation_f32
  then invalid_arg "-score-suffix needs -validation-f32";
  if devices < 1 then invalid_arg "Expected at least one local device";
  let memory_fraction =
    match memory_fraction with
    | None -> 0.84
    | Some _ when not cuda -> invalid_arg "-memory-fraction requires -cuda"
    | Some f ->
      if not Float.(f > 0. && f <= 1.)
      then invalid_arg "-memory-fraction must be in (0, 1]";
      f
  in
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
  if not Float.(0. <= momentum && momentum < 1.)
  then invalid_arg "-momentum must be in [0, 1)";
  let optimizer : Step.optimizer =
    match optimizer_name with
    | "muon" -> Muon
    | "normuon" -> Normuon Polar_express
    | "normuon12" -> Normuon Newton_schulz
    | _ -> invalid_arg "Expected muon, normuon or normuon12"
  in
  let base = if tiny then Model.Config.tiny else Model.Config.reference in
  (* Real data already leaves spare classes. Give both tiny configurations the same input
     stream by adding a new class for the copy head. *)
  let base =
    { base with
      vocabulary = base.vocabulary + Bool.to_int (tiny && copy_head)
    ; ngram_width
    }
  in
  let width = Option.value width ~default:base.width in
  if width <= 0 || width % base.depth <> 0
  then
    raise_s
      [%message
        "Expected positive -width divisible by head depth"
          (width : int)
          (base.depth : int)];
  let copy_window : Copy_head.Window.t =
    match copy_rows, copy_tail with
    | 1, None -> Row
    | 2, None -> Pairs
    | 1, Some length -> Tail { length; groups = sample_groups }
    | 2, Some _ -> invalid_arg "Cannot combine -copy-tail with -copy-rows 2"
    | _ -> invalid_arg "Expected -copy-rows 1 or 2"
  in
  let base = { base with width; mlp_factor; copy_window } in
  let config =
    match architecture with
    | "default" -> base
    | "dense11" -> { base with layers = 11 }
    | "seven" -> Model.Config.seven base
    | "mixed" -> Model.Config.mixed base
    | "mixed9" -> Model.Config.mixed9 base
    | _ -> invalid_arg "Expected default, dense11, seven, mixed or mixed9"
  in
  let config = { config with narrow_window; value_embeddings } in
  let config =
    match compact_mlps, compact_factor with
    | [], None -> config
    | [], Some _ -> invalid_arg "Select a -compact-mlp before setting -compact-factor"
    | _, _ ->
      let positions = Iarray.of_list compact_mlps in
      let factor = Option.value compact_factor ~default:1 in
      { config with compact = Some { positions; factor } }
  in
  let batch = choose batch ~small:2 ~reference:64 in
  let count =
    Option.value_or_thunk accumulation ~default:(fun () ->
      if tiny then 2 else per_replica ~global:8 ~flag:"-accumulation")
  in
  let time = choose context ~small:8 ~reference:1024 in
  let steps = choose steps ~small:10 ~reference:3250 in
  let schedule_steps = Option.value schedule_steps ~default:steps in
  let input_vocabulary = config.vocabulary - Bool.to_int copy_head in
  let samplers : Gpt.Candidate_set.sampling iarray =
    let open Gpt.Candidate_set in
    Iarray.init devices ~f:(fun _ ->
      match sampling with
      | "rotating" -> Rotating
      | "corrected" -> Corrected
      | "stratified" ->
        let labels = if tiny then 32 else 1 lsl 20 in
        Stratified (Frequency.create ~vocabulary:input_vocabulary ~labels)
      | _ -> invalid_arg "Unknown negative sampling policy")
  in
  let candidates =
    Step.Candidate_schedule.create
      ~vocabulary:config.vocabulary
      ~schedule_steps
      ~sampled_classes
      ~sampled_updates
      ~stages:sampled_stages
  in
  Option.iter mtp_schedule_steps ~f:(fun n ->
    if n <= 0 then invalid_arg "Expected positive -mtp-schedule-steps");
  let gap = choose gap ~small:2 ~reference:250 in
  let validation =
    Option.value_or_thunk validation ~default:(fun () ->
      if tiny then 1 else per_replica ~global:160 ~flag:"-validation")
  in
  if List.exists [ batch; count; time; steps; gap; validation; shards ] ~f:(fun n ->
       n <= 0)
     || steps > schedule_steps
  then invalid_arg "Expected positive sizes and steps <= schedule-steps";
  if sample_groups < 1 || batch % sample_groups <> 0
  then invalid_arg "-sample-groups must be a positive divisor of -batch";
  if copy_rows <> 1 && not copy_head then invalid_arg "-copy-rows needs -copy-head";
  if Option.is_some copy_tail && not copy_head
  then invalid_arg "-copy-tail needs -copy-head";
  Copy_head.Window.check copy_window ~batch ~time ~sample_groups;
  if not (tiny || cuda)
  then invalid_arg "Use -cuda for the full recipe, or -tiny for a smoke test";
  let product a b =
    if a > Int.max_value / b
    then invalid_arg "Token count exceeds the OCaml integer range";
    a * b
  in
  let local_targets = product batch time in
  let microbatch = product local_targets devices in
  let plan = Batch_schedule.create ~initial_count:count ~steps ~schedule_steps stages in
  Option.iter head_rate ~f:(fun rate ->
    let rate = Float32.of_float rate in
    if not (Float32.is_finite rate && Float32.(rate > 0.s))
    then invalid_arg "-head-rate must be finite and positive in Float32";
    Iarray.iter
      plan
      ~f:(fun { Batch_schedule.rate_scale; first_microbatch = _; count = _ } ->
        let peak = Float32.(rate * of_float rate_scale) in
        if not (Float32.is_finite peak && Float32.(peak > 0.s))
        then invalid_arg "Scaled -head-rate must be finite and positive in Float32"));
  if tie_steps < 0 || tie_steps > schedule_steps
  then invalid_arg "-tie-steps must fit within the training schedule";
  Option.iter tail_window ~f:(fun n ->
    if n <= 0 || n > schedule_steps
    then invalid_arg "-tail-window must fit within the training schedule");
  let last = Iarray.last_exn plan in
  let train_tokens = product microbatch (last.first_microbatch + last.count) in
  let ~up, ~down =
    match fp8_mlp, fp8_up, fp8_down with
    | None, up, down -> ~up, ~down
    | Some _, None, None -> ~up:fp8_mlp, ~down:fp8_mlp
    | Some _, _, _ ->
      invalid_arg "Use -fp8-mlp or the individual -fp8-mlp-up and -fp8-mlp-down flags"
  in
  if lagged && Option.is_none down
  then invalid_arg "-fp8-lagged requires an FP8 down projection";
  if lagged && unbounded_down
  then invalid_arg "Use -fp8-unbounded-down only with fixed scales";
  if unbounded_down && Option.is_none down
  then invalid_arg "-fp8-unbounded-down requires an FP8 down projection";
  let gradient_scale = Option.value fp8_dscale ~default:64. in
  if Option.is_some fp8_dscale
     && not
          (List.mem [ up; down ] (Some Fp8_mode.Full) ~equal:[%equal: Fp8_mode.t option])
  then invalid_arg "-fp8-dscale requires at least one MLP projection in full FP8 mode";
  let use_fp8 =
    List.exists [ fp8_head; fp8_qkv; fp8_project; up; down ] ~f:Option.is_some
  in
  let fp8_updates =
    match fp8_updates with
    | None -> if use_fp8 then schedule_steps else 0
    | Some _ when not use_fp8 ->
      invalid_arg "-fp8-updates requires at least one FP8 projection"
    | Some n ->
      if n < 0 || n > schedule_steps
      then invalid_arg "-fp8-updates is outside the schedule";
      n
  in
  let config = if use_fp8 then { config with bf16 = true } else config in
  (* The loss averages local tokens across all microbatches before the final mean across
     replicas. Use the count of the current batch stage for all gradient scales. *)
  let training ~count =
    let local_tokens = Float.of_int (product microbatch count / devices) in
    let precision ~scale : Fp8_mode.t option -> Model.Config.fp8 = function
      | None -> Disabled
      | Some Ste -> Straight_through
      | Some Full ->
        let scale = scale *. local_tokens in
        if not (Operators_intf.Fp8.valid_scale scale)
        then invalid_arg "Expected a positive invertible Float32 FP8 gradient scale";
        Round_gradients { scale }
    in
    (* One FP8 unit of range per target after the loss mean and accumulation. *)
    let attention = precision ~scale:448. in
    { config with
      fp8_head = precision fp8_head ~scale:256.
    ; fp8_qkv = attention fp8_qkv
    ; fp8_project = attention fp8_project
    ; fp8_up = precision up ~scale:gradient_scale
    ; fp8_down = precision down ~scale:gradient_scale
    ; saturated_down_gradient =
        (if unbounded_down then `Straight_through else config.saturated_down_gradient)
    }
  in
  let eval_tokens = product validation microbatch in
  let first_eligible = if late_validation then steps - (steps / 4) else 1 in
  let validation_time = Option.value validation_context ~default:time in
  if validation_time <= 0 || local_targets % validation_time <> 0
  then invalid_arg "-validation-context must be a positive divisor of -batch * -context";
  if time = Int.max_value || validation_time = Int.max_value
  then invalid_arg "Window length overflows";
  let validation_batch = local_targets / validation_time in
  if score_overlap && ((not validation_f32) || validation_time % 2 <> 0)
  then invalid_arg "-score-overlap needs -validation-f32 and an even validation context";
  if validation_batch % copy_rows <> 0
  then invalid_arg "-validation-context leaves an incomplete copy window on each device";
  let initial_rows =
    Copy_head.Window.initial_rows
      copy_window
      ~batch:validation_batch
      ~time:validation_time
  in
  ignore (product validation_batch (validation_time + 1) : int);
  Iarray.iter plan ~f:(fun stage ->
    ignore (training ~count:stage.count : Model.Config.t);
    ignore (product (product stage.count batch) (time + 1) : int));
  Option.iter ngram_width ~f:(fun d ->
    if Option.is_none ngram_rows then invalid_arg "-ngram-width requires -ngram-rows";
    if d <= 0 then invalid_arg "Expected positive -ngram-width");
  if ngram_host && Option.is_none ngram_rows
  then invalid_arg "-ngram-host requires -ngram-rows";
  if ngram_prefetch && ((not prefetch) || Option.is_none ngram_rows)
  then invalid_arg "-ngram-prefetch requires -ngram-rows and -prefetch";
  (match ngram_rows with
   | None ->
     if Option.is_some ngram_normal || Option.is_some ngram_rate
     then invalid_arg "-ngram-normal and -ngram-rate require -ngram-rows"
   | Some _ ->
     if devices <> 1 || score_suffix || score_overlap || not validation_f32
     then
       invalid_arg
         "Sparse n-grams require one device, -validation-f32 and ordinary scoring";
     if Option.is_some tail_window
     then invalid_arg "-tail-window cannot average sparse n-gram rows");
  let data = if tiny then None else Some (Nano_data.load_fineweb ~shards) in
  Option.iter data ~f:(fun data ->
    if train_tokens >= Nano_data.length data ~split:`Train
    then invalid_arg "Increase -shards for this many training tokens";
    if eval_tokens >= Nano_data.length data ~split:`Validation
    then invalid_arg "Validation prefix is too long");
  let shard_plan =
    match data, shard_local with
    | Some data, true ->
      Some
        (Nano_data.training_plan
           data
           ~targets_per_microbatch:microbatch
           ~counts:(Iarray.map plan ~f:(fun stage -> stage.count)))
    | None, _ | _, false -> None
  in
  (* Sequential rows share exactly their boundary token. Rows in a local sampling group
     are contiguous on this replica. *)
  let windows ~replica ~split ~index =
    (* Read fresh windows. At each seam the last target becomes the next row's first
       input. Reshaping the existing rows would duplicate or drop those tokens. *)
    let ~batch, ~time =
      match split with
      | `Train -> ~batch, ~time
      | `Validation -> ~batch:validation_batch, ~time:validation_time
    in
    let global_batch = product batch devices in
    let ~data, ~step, ~count =
      match split with
      | `Validation -> ~data, ~step:index, ~count:1
      | `Train ->
        let { Batch_schedule.count; first_microbatch; rate_scale = _ } = plan.:(index) in
        (match shard_plan with
         | None -> ~data, ~step:first_microbatch, ~count
         | Some shards ->
           let ~data, ~step = shards.:(index) in
           ~data:(Some data), ~step, ~count)
    in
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
          I64.of_int (((i * time) + column) % input_vocabulary))
      |> Value.of_typed_tensor
  in
  let client =
    match cuda with
    | true ->
      Openxla.Client.gpus
        ~memory_fraction
        ~preallocate:true
        ~devices:(Iarray.init devices ~f:Fn.id)
        ()
    | false -> Openxla.Client.cpus ~count:devices
  in
  let ngram =
    Option.map ngram_rows ~f:(fun rows_per_channel ->
      let ngram_rate = Option.value ngram_rate ~default:0.56 in
      let table_width = Option.value ngram_width ~default:width in
      printf
        "ngram_rows=%d ngram_width=%d normalized=%b ngram_rate=%g\n%!"
        rows_per_channel
        table_width
        (Option.is_some ngram_normal)
        ngram_rate;
      Option.iter ngram_width ~f:(fun d -> printf "ngram_projection=%dx%d\n%!" d width);
      if ngram_prefetch then printf "ngram_prefetch=true\n%!";
      if ngram_host then printf "ngram_host=true\n%!";
      Ngram.create
        ~host:ngram_host
        ~client
        ~rows_per_channel
        ~normal:ngram_normal
        ~model_width:width
        ~width:table_width
        ~seed
        ~peak:ngram_rate)
  in
  let summary =
    match stages with
    | [] -> sprintf "tokens_per_update=%d" (microbatch * count)
    | _ :: _ -> sprintf "train_tokens=%d" train_tokens
  in
  printf
    "speedrun batch=%d accumulation=%d replicas=%d %s eval_tokens=%d steps=%d seed=%d \
     optimizer=%s record_rates=%b bias=%b fp8_head=%s fp8_qkv=%s fp8_project=%s \
     fp8_mlp=%s fp8_up=%s fp8_down=%s dscale=%g unbounded_down=%b lagged=%b \
     fp8_updates=%d\n\
     %!"
    batch
    count
    devices
    summary
    eval_tokens
    steps
    seed
    optimizer_name
    record_rates
    bias
    (Fp8_mode.describe fp8_head)
    (Fp8_mode.describe fp8_qkv)
    (Fp8_mode.describe fp8_project)
    (if Option.equal Fp8_mode.equal up down then Fp8_mode.describe up else "split")
    (Fp8_mode.describe up)
    (Fp8_mode.describe down)
    gradient_scale
    unbounded_down
    lagged
    fp8_updates;
  Option.iter mtp_schedule_steps ~f:(fun steps ->
    printf "mtp_schedule_steps=%d\n%!" steps);
  if late_validation || Option.is_some validation_context
  then
    printf
      "validation_plan context=%d batch=%d first_eligible=%d\n%!"
      validation_time
      validation_batch
      first_eligible;
  Option.iter head_rate ~f:(fun rate -> printf "head_rate=%g\n%!" rate);
  if longer_head_memory then printf "longer_head_memory=true\n%!";
  if tie_steps > 0 then printf "tie_steps=%d\n%!" tie_steps;
  if not (Float.equal momentum 0.95) then printf "momentum=%g\n%!" momentum;
  let state =
    (match copy_head, copy_window with
     | false, _ -> ()
     | true, (Row | Pairs) -> printf "copy_head=true depth=%d\n%!" config.depth
     | true, Tail { length; groups = _ } ->
       printf "copy_head=true depth=%d tail=%d\n%!" config.depth length);
    if copy_rows <> 1 then printf "copy_rows=%d\n%!" copy_rows;
    let params = Model.create ~config ~seed ~bias ~copy_head in
    let parameters =
      Model.tree_of_t params
      |> Value_tree.flatten
      |> List.sum (module Int) ~f:(fun value ->
        Iarray.fold (Value.dims value) ~init:1 ~f:Int.( * ))
    in
    printf
      "architecture=%s mlps=%d attention=%d narrowed=%d parameters=%d width=%d heads=%d\n\
       %!"
      architecture
      config.layers
      (Model.Config.attention_count config)
      (Model.Config.narrow_count config)
      parameters
      width
      (width / config.depth);
    if mlp_factor <> 4
    then printf "mlp_factor=%d hidden=%d\n%!" mlp_factor (mlp_factor * width);
    (match value_embeddings with
     | true -> printf "value_embeddings=true\n%!"
     | false -> ());
    Option.iter config.narrow_window ~f:(fun window ->
      printf "narrow_window=%d\n%!" window);
    Option.iter config.compact ~f:(fun { positions; factor } ->
      printf
        "compact_mlps=%s hidden=%d\n%!"
        (Iarray.to_list positions |> List.map ~f:Int.to_string |> String.concat ~sep:",")
        (factor * width));
    let init =
      Fox.pmap
        ~client
        (State.create
           ~optimizer
           ~tied:(tie_steps > 0)
           ~lagged:(lagged && fp8_updates > 0))
    in
    init (Iarray.init devices ~f:(fun _ -> params))
  in
  (* Nano_data checks every token while decoding it. The tiny counter wraps at the
     vocabulary size. *)
  let evaluate =
    let config = if validation_f32 then { config with online_loss = false } else config in
    let inputs params ~index =
      Iarray.mapi params ~f:(fun replica params ->
        params, windows ~index ~replica ~split:`Validation)
    in
    let sequential score params ~record =
      for index = 0 to validation - 1 do
        record (score params ~index)
      done
    in
    match ngram, score_suffix || score_overlap with
    | Some table, _ ->
      let dispatch = if validation = 1 then `Blocking else `Async in
      let run =
        Fox.jit ~client ~check_indices:false ~dispatch (Step.evaluate_memory ~config)
      in
      fun params ~record ->
        (* Dispatching the score hands its inputs to the backend. Queue the next lookup
           before reading that score, but consume it before dispatching another
           full-vocabulary projection. *)
        let pending = ref None in
        let finish () =
          Option.iter !pending ~f:(fun score ->
            pending := None;
            Exn.protect
              ~finally:(fun () -> Fox_jit.release score)
              ~f:(fun () ->
                record (~model:(Value.to_float_exn score), ~mixture:None, ~overlap:None)))
        in
        let submit ~index =
          let rows = windows ~index ~replica:0 ~split:`Validation in
          let layout =
            Value.to_tensor_exn rows
            |> Tensor.reshape ~dims:[: 1; validation_batch; validation_time + 1 :]
            |> Ngram.prepare table
          in
          Ngram.with_embedding layout ~f:(fun embedding ->
            finish ();
            pending := Some (run params.:(0) rows embedding))
        in
        for index = 0 to validation - 1 do
          match submit ~index with
          | () -> ()
          | exception exn ->
            (* Report any earlier device error before a later lookup failure. *)
            let trace = Backtrace.Exn.most_recent () in
            finish ();
            Exn.raise_with_original_backtrace exn trace
        done;
        finish ()
    | None, false ->
      let run = Fox.pmap ~client ~check_indices:false (Step.evaluate ~config) in
      sequential (fun params ~index ->
        ( ~model:(mean_and_release (run (inputs params ~index)))
        , ~mixture:None
        , ~overlap:None ))
    | None, true ->
      let run =
        Fox.pmap
          ~client
          ~result:`Host
          ~check_indices:false
          (Step.evaluate_details ~config ~overlap:score_overlap)
      in
      (* Both the suffix and the shifted windows depend only on the token stream. Process
         the replicas in stream order, including the last row of each batch. *)
      let cache = Int.Table.create () in
      let previous = ref None in
      let prepare ~index inputs =
        if index = 0 then previous := None;
        Iarray.map inputs ~f:(fun (_, rows) ->
          let windows = Value.to_typed_tensor_exn Int64 rows in
          let suffix =
            Option.some_if_thunk score_suffix (fun () -> Suffix.prepare windows)
          in
          let shifted =
            Option.some_if_thunk score_overlap (fun () ->
              let rows = Overlap.shift ~window:copy_window ~previous:!previous windows in
              previous := Some windows;
              Value.of_typed_tensor rows)
          in
          ~suffix, ~shifted)
      in
      let score params ~index =
        let inputs = inputs params ~index in
        let cached =
          Hashtbl.find_or_add cache index ~default:(fun () -> prepare ~index inputs)
        in
        let ordinary =
          run
            (Iarray.mapi inputs ~f:(fun i (params, rows) ->
               let ~suffix, ~shifted:_ = cached.:(i) in
               params, rows, suffix))
        in
        let mean f =
          Iarray.foldi ordinary ~init:0. ~f:(fun replica sum v -> sum +. f replica v)
          /. Float.of_int devices
        in
        let model =
          mean (fun _ (~model, ~mixture:_, ~halves:_) -> Value.to_float_exn model)
        in
        let mixture =
          Option.some_if_thunk score_suffix (fun () ->
            mean (fun _ (~model:_, ~mixture, ~halves:_) ->
              Value.to_float_exn (Option.value_exn mixture)))
        in
        let overlap =
          Option.some_if_thunk score_overlap (fun () ->
            let shifted =
              run
                (Iarray.mapi inputs ~f:(fun i (params, _) ->
                   let ~suffix:_, ~shifted = cached.:(i) in
                   params, Option.value_exn shifted, None))
            in
            let scores (~model:_, ~mixture:_, ~halves) =
              Value.to_typed_tensor_exn Float32 (Option.value_exn halves)
            in
            mean (fun i values ->
              Overlap.mean
                ~initial_rows:(if index = 0 && i = 0 then initial_rows else 0)
                ~ordinary:(scores values)
                ~shifted:(scores shifted.:(i))))
        in
        ~model, ~mixture, ~overlap
      in
      sequential score
  in
  (* Each scan caches all the candidate shapes for one accumulation count and one
     projection precision. Reusing a count in a later stage reuses the scan. *)
  let fp8_scans = Int.Table.create () in
  let ordinary_scans = Int.Table.create () in
  let accumulate ~count ~fp8_active =
    let scans = if fp8_active then fp8_scans else ordinary_scans in
    Hashtbl.find_or_add scans count ~default:(fun () ->
      let config = if fp8_active then training ~count else config in
      Fox.pmap_scan
        ~client
        ~check_indices:false
        ~dispatch:`Async
        ~donate:State.leaves
        (Step.accumulate ~config ~count))
  in
  let finish ~tied =
    Fox.pmap
      ~client
      ~donate:(fun (state, _) -> State.leaves state)
      (Step.finish ~momentum ~optimizer ~record_rates ~tied)
  in
  let untied = finish ~tied:false in
  let tied = finish ~tied:true in
  let tail =
    Option.map tail_window ~f:(fun n ->
      Tail.create ~client ~first:(schedule_steps - n + 1))
  in
  let training = ref 0. in
  let validate params ~step ~averaged =
    let total = ref 0. in
    let blended = ref 0. in
    let strided = ref 0. in
    evaluate params ~record:(fun (~model, ~mixture, ~overlap) ->
      total := !total +. model;
      Option.iter mixture ~f:(fun m -> blended := !blended +. m);
      Option.iter overlap ~f:(fun m -> strided := !strided +. m));
    if score_overlap
    then (
      let loss = !strided /. Float.of_int validation in
      if not (Float.is_finite loss)
      then raise_s [%message "Nonfinite overlap score" (step : int)];
      printf
        "%soverlap step=%d val=%.8f\n%!"
        (if averaged then "averaged_" else "")
        step
        loss);
    if score_suffix
    then (
      let loss = !blended /. Float.of_int validation in
      if not (Float.is_finite loss)
      then raise_s [%message "Nonfinite suffix score" (step : int)];
      printf
        "%ssuffix step=%d val=%.8f\n%!"
        (if averaged then "averaged_" else "")
        step
        loss);
    let loss = !total /. Float.of_int validation in
    if not (Float.is_finite loss) then raise_s [%message "Nonfinite loss" (step : int)];
    printf
      "%s step=%d val=%.8f elapsed_s=%.6f training_s=%.6f\n%!"
      (if averaged then "averaged" else "validation")
      step
      loss
      (now () -. started)
      !training
  in
  let prepare ~step =
    let index = step - 1 in
    let { Batch_schedule.count; first_microbatch; rate_scale = _ } = plan.:(index) in
    let classes = Step.Candidate_schedule.classes candidates ~step in
    Iarray.init devices ~f:(fun replica ->
      let windows =
        windows ~index ~replica ~split:`Train
        |> Value.to_tensor_exn
        |> Tensor.reshape ~dims:[: count; batch; time + 1 :]
      in
      let layout = Option.map ngram ~f:(fun t -> Ngram.prepare t windows) in
      let sampling = samplers.:(replica) in
      let batch =
        windows
        |> Step.Batch.stack
             ~sampling
             ~seed
             ~step
             ~copy_head
             ~mtp_schedule_steps
             ~replica
             ~replicas:devices
             ~vocabulary:config.vocabulary
             ~classes
             ~groups:sample_groups
             ~first_microbatch:(first_microbatch + 1)
      in
      (* Only earlier updates may determine this update's frequency ranking. *)
      (match sampling with
       | Stratified prefix -> Gpt.Candidate_set.Frequency.observe prefix windows
       | Corrected | Rotating -> ());
      if ngram_prefetch then Option.iter layout ~f:Ngram.prefetch;
      ~batch, ~layout)
  in
  let pending = ref None in
  let state = ref state in
  let last_log = ref 0. in
  let previous_tokens = ref 0 in
  Exn.protect
    ~finally:(fun () ->
      Option.iter ngram ~f:Ngram.release;
      Option.iter tail ~f:(fun t -> Option.iter t.weights ~f:Tail.release);
      Iarray.iter !state ~f:(fun s -> List.iter (State.leaves s) ~f:Fox_jit.release))
    ~f:(fun () ->
      validate (Iarray.map !state ~f:State.params) ~step:0 ~averaged:false;
      for step = 1 to steps do
        let before = now () in
        let index = step - 1 in
        let { Batch_schedule.count; first_microbatch; rate_scale } = plan.:(index) in
        let schedule =
          Step.Schedule.create
            ~step
            ~steps:schedule_steps
            ~rate_scale
            ~longer_head_memory
            ~head_rate
        in
        (* Keep logging, prefetch stops and sparse updates on their usual boundaries. A
           validation pass always starts after the current update has finished. *)
        let report = step % gap = 0 || step = steps in
        let score = report && step >= first_eligible in
        let log = report || step = 1 || step % 25 = 0 in
        let batch =
          match !pending with
          | None -> prepare ~step
          | Some (Ok batch) -> batch
          | Some (Error (exn, trace)) -> Exn.raise_with_original_backtrace exn trace
        in
        let advance embedding =
          let inputs =
            Iarray.map2_exn !state batch ~f:(fun init (~batch, ~layout:_) ->
              let inputs =
                match embedding with
                | None -> batch
                | Some value -> Step.Batch.with_embedding batch value
              in
              ~init, ~inputs)
          in
          let accumulated = accumulate ~count ~fp8_active:(step <= fp8_updates) inputs in
          state := Iarray.map accumulated ~f:(fun (~carry, ~outputs:_) -> carry);
          let ~carry:_, ~outputs = accumulated.:(0) in
          outputs.value
        in
        let ~batch:_, ~layout = batch.:(0) in
        (match layout with
         | None -> ignore (advance None : Value.t option)
         | Some layout ->
           let progress = Float.of_int (step - 1) /. Float.of_int schedule_steps in
           let rate = Float.min 1. ((1. -. progress) /. 0.7) *. rate_scale in
           Ngram.update_table layout ~step ~rate ~f:(fun embedding ->
             Option.value_exn (advance (Some embedding))));
        (* The scan owns its uploaded inputs. Use the same host thread while it runs,
           staying within the current timing interval. Defer any preparation error until
           its step so the current update and its device checks always finish first. *)
        (pending
         := match prefetch, log with
            | true, false ->
              Some
                (match prepare ~step:(step + 1) with
                 | batch -> Ok batch
                 | exception exn -> Error (exn, Backtrace.Exn.most_recent ()))
            | false, _ | true, true -> None);
        let updated =
          Iarray.map !state ~f:(fun carry -> carry, schedule)
          |> if step <= tie_steps then tied else untied
        in
        state := Iarray.map updated ~f:(fun (~state, ~loss:_) -> state);
        let loss =
          Iarray.map updated ~f:(fun (~state:_, ~loss) -> loss) |> mean_and_release
        in
        if not (Float.is_finite loss)
        then raise_s [%message "Nonfinite training loss" (step : int)];
        if log then Option.iter ngram ~f:Ngram.wait;
        Option.iter tail ~f:(fun t -> Tail.observe t !state ~step);
        training := !training +. (now () -. before);
        if log
        then (
          let tokens = (first_microbatch + count) * microbatch in
          let rate =
            Float.of_int (tokens - !previous_tokens) /. (!training -. !last_log)
          in
          printf
            "update step=%d loss=%.6f tokens=%d accumulation=%d rate_scale=%g \
             tokens_per_s=%.1f training_s=%.6f\n\
             %!"
            step
            loss
            tokens
            count
            rate_scale
            rate
            !training;
          previous_tokens := tokens;
          last_log := !training);
        if score then validate (Iarray.map !state ~f:State.params) ~step ~averaged:false
      done;
      if steps = schedule_steps
      then
        Option.iter tail ~f:(fun t ->
          let before = now () in
          Tail.with_final t ~client !state ~f:(fun params ->
            training := !training +. (now () -. before);
            validate params ~step:steps ~averaged:true)))
;;

let command =
  let mode =
    Command.Arg_type.enumerated ~accept_unique_prefixes:false (module Fp8_mode)
  in
  Command.basic
    ~summary:"Measure a modern decoder on consecutive FineWeb tokens"
    (let%map_open.Command architecture =
       flag
         "-architecture"
         (optional_with_default "default" string)
         ~doc:"NAME default, dense11, seven, mixed or mixed9"
     and mlp_factor =
       flag
         "-mlp-factor"
         (optional_with_default 4 int)
         ~doc:"N Hidden width of ordinary MLPs in multiples of residual width (1 to 4)"
     and value_embeddings =
       flag
         "-value-embeddings"
         no_arg
         ~doc:
           " Add token embeddings to four attention value projections in mixed and mixed9"
     and narrow_window =
       flag
         "-narrow-window"
         (optional int)
         ~doc:
           "N Attend to the last N keys including the current one in mixed narrow layers"
     and ngram_host =
       flag "-ngram-host" no_arg ~doc:" Store the sparse table in host memory"
     and ngram_rows =
       flag "-ngram-rows" (optional int) ~doc:"N Sparse rows per n-gram order"
     and ngram_width =
       flag
         "-ngram-width"
         (optional int)
         ~doc:"D Learn a projection from D-wide n-gram rows to the residual width"
     and ngram_normal =
       flag
         "-ngram-normal"
         (optional string)
         ~doc:"PATH Optional 50304-entry uint16 normalization map"
     and ngram_prefetch =
       flag
         "-ngram-prefetch"
         no_arg
         ~doc:" With -prefetch, queue the next sparse lookup before the dense optimizer"
     and ngram_rate =
       flag "-ngram-rate" (optional float) ~doc:"LR Peak n-gram rate (default 0.56)"
     and compact_mlps =
       flag
         "-compact-mlp"
         (listed int)
         ~doc:
           "I Use a smaller bias-free MLP at zero-based index I, repeat in increasing \
            order"
     and compact_factor =
       flag
         "-compact-factor"
         (optional int)
         ~doc:"N Hidden width of compact MLPs in multiples of residual width (1, 2 or 3)"
     and width =
       flag
         "-width"
         (optional int)
         ~doc:
           "N Residual width in multiples of 128 (default 768), or 8 with -tiny (default \
            16)"
     and tiny = flag "-tiny" no_arg ~doc:" Run a small deterministic task"
     and bias =
       flag
         "-bias"
         no_arg
         ~doc:" Train biases for attention, ordinary MLPs and the classifier"
     and copy_rows =
       flag
         "-copy-rows"
         (optional_with_default 1 int)
         ~doc:"N Let the copy head see one or two consecutive rows within each group"
     and copy_tail =
       flag
         "-copy-tail"
         (optional int)
         ~doc:
           "N Let the copy head read the last N inputs of the preceding row in each group"
     and copy_head =
       flag
         "-copy-head"
         no_arg
         ~doc:" Mix predictions with earlier tokens from the same document"
     and fp8_head = flag "-fp8-head" (optional mode) ~doc:"MODE Classifier"
     and fp8_qkv =
       flag "-fp8-qkv" (optional mode) ~doc:"MODE Packed query/key/value projection"
     and fp8_project =
       flag
         "-fp8-attention-output"
         (optional mode)
         ~doc:"MODE Attention output projection"
     and fp8_mlp = flag "-fp8-mlp" (optional mode) ~doc:"MODE Ordinary MLP projections"
     and fp8_up =
       flag
         "-fp8-mlp-up"
         (optional mode)
         ~doc:"MODE MLP expansion before the squared ReLU"
     and fp8_down =
       flag
         "-fp8-mlp-down"
         (optional mode)
         ~doc:"MODE MLP contraction after the squared ReLU"
     and fp8_updates =
       flag
         "-fp8-updates"
         (optional int)
         ~doc:
           "N Use the selected FP8 projections for updates 1 through N, then return to \
            Bfloat16"
     and lagged =
       flag
         "-fp8-lagged"
         no_arg
         ~doc:" Scale ordinary MLPs with the preceding optimizer update's peaks"
     and unbounded_down =
       flag
         "-fp8-unbounded-down"
         no_arg
         ~doc:
           " Reproduce the original, potentially unstable derivative through saturated \
            squared ReLU inputs"
     and fp8_dscale =
       flag
         "-fp8-dscale"
         (optional float)
         ~doc:"SCALE MLP output-gradient scale per token (default 64)"
     and optimizer =
       flag
         "-optimizer"
         (optional_with_default "muon" string)
         ~doc:"NAME muon (default), normuon (Polar Express) or normuon12 (Newton-Schulz)"
     and tie_steps =
       flag
         "-tie-steps"
         (optional_with_default 0 int)
         ~doc:"N Share embedding and classifier weights for the first N updates"
     and momentum =
       flag
         "-momentum"
         (optional_with_default 0.95 float)
         ~doc:"BETA Momentum for Muon and NorMuon, in [0, 1)"
     and record_rates =
       flag
         "-record-rates"
         no_arg
         ~doc:" Use the NorMuon record's AdamW rates and disable auxiliary weight decay"
     and head_rate =
       flag
         "-head-rate"
         (optional float)
         ~doc:"RATE Peak AdamW rate for the output token table"
     and longer_head_memory =
       flag
         "-longer-head-memory"
         no_arg
         ~doc:" Double the half-life of the output table's AdamW second moment"
     and shard_local =
       flag "-shard-local" no_arg ~doc:" Skip shard tails like modded-nanoGPT"
     and prefetch =
       flag
         "-prefetch"
         no_arg
         ~doc:" Prepare the next host batch during device gradient accumulation"
     and score_suffix =
       flag
         "-score-suffix"
         no_arg
         ~doc:" Also score document suffixes during Float32 validation"
     and score_overlap =
       flag "-score-overlap" no_arg ~doc:" Also evaluate at half-window stride"
     and tail_window =
       flag
         "-tail-window"
         (optional int)
         ~doc:"N Also evaluate averaged projections over the final N updates"
     and validation_f32 =
       flag "-validation-f32" no_arg ~doc:" Score bounded logits in Float32"
     and sampling =
       flag
         "-sampling"
         (optional_with_default "rotating" string)
         ~doc:"POLICY rotating (default), corrected or stratified"
     and sample_groups =
       flag
         "-sample-groups"
         (optional_with_default 1 int)
         ~doc:"N Draw N separate vocabularies per local training microbatch"
     and sampled_classes =
       flag
         "-sampled-classes"
         (optional int)
         ~doc:"N Candidate classes per sampling group"
     and sampled_updates =
       flag
         "-sampled-updates"
         (optional int)
         ~doc:"N First updates with a reduced classifier"
     and sampled_stages =
       flag
         "-sampled-stage"
         (listed (Arg_type.create Step.Candidate_schedule.stage_of_string))
         ~doc:"STEP,CLASSES Start a stage at STEP, using a candidate count or full"
     and cuda = flag "-cuda" no_arg ~doc:" Use CUDA"
     and memory_fraction =
       flag
         "-memory-fraction"
         (optional float)
         ~doc:"FRACTION Preallocate this share of each GPU for XLA (default 0.84)"
     and devices =
       flag "-devices" (optional_with_default 1 int) ~doc:"N Local device count"
     and batch = flag "-batch" (optional int) ~doc:"N Sequences per device and microbatch"
     and accumulation =
       flag "-accumulation" (optional int) ~doc:"N Microbatches per update"
     and stages =
       flag
         "-stage"
         (listed (Arg_type.create Batch_schedule.Stage.of_string))
         ~doc:"STEP,COUNT[,SCALE] Change accumulation and scale the learning rate"
     and context = flag "-context" (optional int) ~doc:"N Tokens in each sequence"
     and steps = flag "-steps" (optional int) ~doc:"N Number of updates"
     and schedule_steps =
       flag "-schedule-steps" (optional int) ~doc:"N Total updates for rate decay"
     and mtp_schedule_steps =
       flag
         "-mtp-schedule-steps"
         (optional int)
         ~doc:"N Enable early multi-token prediction over an N-update schedule"
     and gap = flag "-gap" (optional int) ~doc:"N Updates per validation"
     and late_validation =
       flag
         "-late-validation"
         no_arg
         ~doc:" Score startup, final-quarter multiples of -gap and the last step"
     and validation_context =
       flag
         "-validation-context"
         (optional int)
         ~doc:"T Predictions per validation row at fixed targets per microbatch"
     and validation =
       flag "-validation" (optional int) ~doc:"N Global microbatches to score"
     and seed = flag "-seed" (optional_with_default 1337 int) ~doc:"N Initialization seed"
     and shards =
       flag "-shards" (optional_with_default 18 int) ~doc:"N Training shards"
     in
     fun () ->
       run
         ~architecture
         ~mlp_factor
         ~value_embeddings
         ~narrow_window
         ~ngram_rows
         ~ngram_width
         ~ngram_normal
         ~ngram_rate
         ~ngram_prefetch
         ~ngram_host
         ~compact_mlps
         ~compact_factor
         ~width
         ~tiny
         ~bias
         ~copy_head
         ~copy_rows
         ~copy_tail
         ~fp8_head
         ~fp8_qkv
         ~fp8_project
         ~fp8_mlp
         ~fp8_up
         ~fp8_down
         ~fp8_dscale
         ~fp8_updates
         ~unbounded_down
         ~lagged
         ~optimizer
         ~momentum
         ~record_rates
         ~head_rate
         ~longer_head_memory
         ~tie_steps
         ~shard_local
         ~prefetch
         ~validation_f32
         ~sampling
         ~score_suffix
         ~score_overlap
         ~tail_window
         ~sampled_classes
         ~sample_groups
         ~sampled_updates
         ~sampled_stages
         ~cuda
         ~memory_fraction
         ~devices
         ~batch
         ~accumulation
         ~stages
         ~context
         ~steps
         ~schedule_steps
         ~mtp_schedule_steps
         ~gap
         ~validation
         ~validation_context
         ~late_validation
         ~seed
         ~shards)
;;

let () = Command_unix.run command
