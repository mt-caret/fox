open! Core
open! Ox
open! Fox_core
open! Hnet
open! Training

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let parameter_count model =
  Network.tree_of_t model
  |> Value_tree.flatten
  |> List.sum (module Int) ~f:(fun v -> Iarray.fold (Value.dims v) ~init:1 ~f:( * ))
;;

let leaves state = State.tree_of_t state |> Value_tree.flatten

let read_metrics ({ nats; ratio; fraction } : Metrics.t) =
  let read x =
    let x = Value.to_float_exn x in
    if not (Float.is_finite x) then failwith "Nonfinite H-Net training metric";
    x
  in
  ~bpb:(read nats /. Float.log 2.), ~fraction:(read fraction), ~ratio:(read ratio)
;;

let release_metrics metrics =
  Metrics.tree_of_t metrics |> Value_tree.flatten |> List.iter ~f:Fox_jit.release
;;

let consume metrics =
  Exn.protect
    ~finally:(fun () -> release_metrics metrics)
    ~f:(fun () -> read_metrics metrics)
;;

let with_plan ~client ~config ~context ~bucket ~capacity =
  let plan = Fox.jit ~client (Training.plan ~config) in
  fun ~weights window ~f ->
    if bucket = 0 && capacity = 0
    then f ~slots:context ~boundaries:None window
    else (
      let window = Fox_jit.device_put ~client window in
      Exn.protect
        ~finally:(fun () -> Fox_jit.release window)
        ~f:(fun () ->
          let ~boundaries, ~required = plan weights window in
          Exn.protect
            ~finally:(fun () ->
              Fox_jit.release boundaries;
              Fox_jit.release required)
            ~f:(fun () ->
              let count = Value.to_i64_exn required |> I64.to_int_exn in
              (* Capacity is a fast path, never a limit on the number of boundaries.
                 Choose before dispatch so a long row cannot lose a chunk or require
                 rolling back an optimizer update. *)
              let slots =
                if capacity = 0
                then Int.min context (Int.round_up ~to_multiple_of:bucket count)
                else if count <= capacity
                then capacity
                else context
              in
              f ~slots ~boundaries:(Some boundaries) window)))
;;

let train
  ~config
  ~cuda
  ~data
  ~split_byte
  ~context
  ~batch
  ~bucket
  ~capacity
  ~steps
  ~peak
  ~seed
  ~log_every
  ~eval_every
  ~eval_batches
  =
  if steps <= 0
     || log_every <= 0
     || eval_every <= 0
     || bucket < 0
     || bucket > context
     || not Float.(is_finite peak && peak > 0.)
  then
    invalid_arg
      "Expected positive steps, intervals and rate, and a bucket within the context";
  if capacity < 0 || capacity >= context || (capacity <> 0 && bucket <> 0)
  then invalid_arg "Use -capacity below the context length and without -bucket";
  let started = now () in
  let bytes =
    match data with
    | Some path -> In_channel.read_all path
    | None -> Fox_datasets.Datasets.shakespeare ()
  in
  let corpus = Corpus.create ?split_byte bytes ~context ~batch in
  let validation = Corpus.validation corpus ~batches:eval_batches in
  let rng = Splittable_random.of_int seed in
  let client =
    if cuda
    then Openxla.Client.gpus ~devices:[: 0 :] ~preallocate:false ()
    else Openxla.Client.cpu ()
  in
  let initial =
    let weights = Network.create ~config ~seed in
    printf
      "parameters=%d corpus_bytes=%d context=%d batch=%d steps=%d seed=%d bucket=%d \
       capacity=%d peak=%g held_out_targets=%d split_byte=%d\n\
       %!"
      (parameter_count weights)
      (String.length bytes)
      context
      batch
      steps
      seed
      bucket
      capacity
      peak
      (eval_batches * batch * context)
      (Corpus.split_byte corpus);
    print_s [%sexp (config : Network.Config.t)];
    State.create weights
    |> State.tree_of_t
    |> Value_tree.map ~f:(Fox_jit.device_put ~client)
    |> State.t_of_tree
  in
  let state = ref initial in
  let evaluate = Fox.jit ~client ~result:`Host (Training.evaluate ~config) in
  let training_s = ref 0. in
  let eval_s = ref 0. in
  let cached_s = ref 0. in
  let report step =
    let before = now () in
    let weights = State.weights !state in
    let bpb = ref 0. in
    let retained = ref 0. in
    Iarray.iter validation ~f:(fun window ->
      let ~bpb:loss, ~fraction, ~ratio:_ = consume (evaluate weights window) in
      bpb := !bpb +. loss;
      retained := !retained +. fraction);
    let count = Float.of_int eval_batches in
    eval_s := !eval_s +. (now () -. before);
    printf
      "step=%d elapsed_s=%.3f valid_bpb=%.5f valid_bytes_per_chunk=%.3f train_s=%.3f \
       cached_s=%.3f train_bytes=%d\n\
       %!"
      step
      (now () -. started)
      (!bpb /. count)
      (count /. !retained)
      !training_s
      !cached_s
      (step * batch * context)
  in
  let with_plan = with_plan ~client ~config ~context ~bucket ~capacity in
  let updates = Int.Table.create () in
  let compile slots =
    Fox.jit
      ~client
      ~donate:(fun (~boundaries:_, state, _, _) -> leaves state)
      (Training.step ~config ~slots)
  in
  let allocated = ref 0 in
  let full_steps = ref 0 in
  let update step =
    let before = now () in
    let learning_rate =
      Fox_optim.cosine_decay
        ~warmup_steps:(steps / 10)
        ~steps
        ~peak
        ~final:(peak *. 0.1)
        ~step:(step - 1)
    in
    let schedule = Schedule.create ~step ~learning_rate in
    let window = Corpus.sample corpus ~rng in
    let ~slots, ~cached, ~metrics =
      with_plan
        ~weights:(State.weights !state).outer
        window
        ~f:(fun ~slots ~boundaries window ->
          let cached = Hashtbl.mem updates slots in
          let run =
            Hashtbl.find_or_add updates slots ~default:(fun () -> compile slots)
          in
          let ~state:next, ~metrics = run ?boundaries !state schedule window in
          state := next;
          ~slots, ~cached, ~metrics)
    in
    let log = (not cached) || step % log_every = 0 || step = steps in
    let sample =
      if log
      then Some (consume metrics)
      else (
        release_metrics metrics;
        None)
    in
    let duration = now () -. before in
    training_s := !training_s +. duration;
    if cached then cached_s := !cached_s +. duration;
    allocated := !allocated + slots;
    if slots = context then Int.incr full_steps;
    Option.iter sample ~f:(fun (~bpb, ~fraction, ~ratio) ->
      printf
        "step=%d train_bpb=%.4f ratio=%.4f retained=%.3f slots=%d first_use=%b \
         step_ms=%.3f\n\
         %!"
        step
        bpb
        ratio
        fraction
        slots
        (not cached)
        (duration *. 1e3))
  in
  Exn.protect
    ~finally:(fun () -> List.iter (leaves !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      let setup_s = now () -. started in
      report 0;
      for step = 1 to steps do
        update step;
        if step % eval_every = 0 || step = steps then report step
      done;
      let ~bpb:train_bpb, ~fraction:retained, ~ratio:_ =
        read_metrics (State.totals !state)
      in
      let wall_s = now () -. started in
      let n = Float.of_int steps in
      let specialized = Hashtbl.length updates in
      let bytes_per_s steps seconds =
        if Float.(seconds > 0.)
        then Float.of_int (steps * batch * context) /. seconds
        else 0.
      in
      printf
        "wall_s=%.3f train_s=%.3f train_bytes_per_s=%.0f cached_bytes_per_s=%.0f \
         first_uses=%d mean_train_bpb=%.4f bytes_per_chunk=%.3f allocated_fraction=%.4f \
         train_bytes=%d wall_bytes_per_s=%.0f setup_s=%.3f eval_s=%.3f first_use_s=%.3f \
         cached_s=%.3f full_context_steps=%d\n\
         %!"
        wall_s
        !training_s
        (bytes_per_s steps !training_s)
        (bytes_per_s (steps - specialized) !cached_s)
        specialized
        (train_bpb /. n)
        (n /. retained)
        (Float.of_int !allocated /. (n *. Float.of_int context))
        (steps * batch * context)
        (bytes_per_s steps wall_s)
        setup_s
        !eval_s
        (!training_s -. !cached_s)
        !cached_s
        !full_steps)
;;

let command =
  Command.basic ~summary:"Train H-Net or a flat Transformer on raw bytes"
  @@
  let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use the first visible GPU"
  and data =
    flag "-data" (optional string) ~doc:"FILE Read raw bytes instead of Tiny Shakespeare"
  and split_byte =
    flag
      "-split-byte"
      (optional int)
      ~doc:"N Zero-based index of first held-out byte (defaults to 90% of the file)"
  and profile =
    flag
      "-profile"
      (optional_with_default "small" string)
      ~doc:"NAME tiny, small, medium or large"
  and model =
    flag
      "-model"
      (optional_with_default "hnet" string)
      ~doc:"NAME hnet, transformer-outer, flat or flat-narrow"
  and layers =
    flag "-layers" (optional int) ~doc:"N Override main Transformer layer count"
  and outer_layers =
    flag "-outer-layers" (optional int) ~doc:"N Layers in each encoder and decoder"
  and outer_width =
    flag "-outer-width" (optional int) ~doc:"N Width of the encoder and decoder"
  and inner_width =
    flag "-inner-width" (optional int) ~doc:"N Main width at the profile's head depth"
  and context = flag "-context" (optional_with_default 128 int) ~doc:"N Bytes per row"
  and batch = flag "-batch" (optional_with_default 8 int) ~doc:"N Rows per update"
  and bucket =
    flag
      "-bucket"
      (optional_with_default 0 int)
      ~doc:"N Round maximum chunks up to this multiple, zero uses full context"
  and capacity =
    flag
      "-capacity"
      (optional_with_default 0 int)
      ~doc:"N Use N slots if every row fits, otherwise use the full context"
  and steps = flag "-steps" (optional_with_default 500 int) ~doc:"N Optimizer updates"
  and peak =
    flag
      "-learning-rate"
      (optional_with_default 0.001 float)
      ~doc:"RATE Peak inner learning rate"
  and target =
    flag "-target" (optional_with_default 6. float) ~doc:"N Desired bytes per chunk"
  and seed =
    flag "-seed" (optional_with_default 1337 int) ~doc:"N Parameter and data seed"
  and log_every =
    flag "-log-every" (optional_with_default 50 int) ~doc:"N Print every N updates"
  and eval_every =
    flag
      "-eval-every"
      (optional int)
      ~doc:"N Validate every N steps (default: ten intervals)"
  and eval_batches =
    flag "-eval-batches" (optional_with_default 4 int) ~doc:"N Fixed held-out batches"
  and bf16 = flag "-bf16" no_arg ~doc:" Use Bfloat16 operands for dense layers"
  and bf16_products =
    flag
      "-bf16-products"
      no_arg
      ~doc:" Round dense outputs and backward products too (implies -bf16)"
  and bf16_ssd =
    flag
      "-bf16-ssd"
      no_arg
      ~doc:" Also use Bfloat16 products in local SSD (needs -bf16-products)"
  and fused_attention =
    flag "-fused-attention" no_arg ~doc:" Use cuDNN attention with -cuda -bf16"
  in
  fun () ->
    let open Network.Config in
    let config =
      match profile with
      | "tiny" -> tiny
      | "small" -> small
      | "medium" -> medium
      | "large" -> large
      | _ -> invalid_arg "Unknown -profile"
    in
    let config =
      match model with
      | "hnet" -> config
      | "transformer-outer" -> { config with architecture = Transformer_outer }
      | "flat" -> { config with architecture = Flat }
      | "flat-narrow" ->
        (* Use the same width and head depth as the optional outer Transformer. *)
        { config with
          architecture = Flat
        ; width = config.outer_width
        ; heads = config.outer_width / config.depth
        }
      | _ -> invalid_arg "Unknown -model"
    in
    let products : Layers.products =
      match bf16, bf16_products, bf16_ssd, config.architecture with
      | _, true, true, Hnet -> Bfloat16_mixed_ssd
      | _, _, true, _ -> invalid_arg "-bf16-ssd requires -model hnet and -bf16-products"
      | _, true, false, _ -> Bfloat16_products
      | true, false, false, _ -> Bfloat16_inputs
      | false, false, false, _ -> Float32
    in
    if fused_attention && not (cuda && (bf16 || bf16_products))
    then invalid_arg "-fused-attention requires -cuda and either -bf16 or -bf16-products";
    (match config.architecture with
     | Flat when bucket <> 0 || capacity <> 0 ->
       invalid_arg "A flat model has no chunk buckets"
     | _ -> ());
    let layers = Option.value layers ~default:config.layers in
    let ~outer_width, ~outer_layers =
      match config.architecture, outer_width, outer_layers with
      | Flat, None, None ->
        ~outer_width:config.outer_width, ~outer_layers:config.outer_layers
      | Flat, _, _ -> invalid_arg "A flat model has no outer layers"
      | (Hnet | Transformer_outer), _, _ ->
        ( ~outer_width:(Option.value outer_width ~default:config.outer_width)
        , ~outer_layers:(Option.value outer_layers ~default:config.outer_layers) )
    in
    let width = Option.value inner_width ~default:config.width in
    let head_depth = config.width / config.heads in
    if width % head_depth <> 0
    then
      raise_s
        [%message
          "Inner width must be a multiple of the head depth"
            (width : int)
            (head_depth : int)];
    let config =
      { config with
        layers
      ; outer_width
      ; outer_layers
      ; width
      ; heads = width / head_depth
      ; target
      ; products
      ; fused_attention
      }
    in
    train
      ~config
      ~cuda
      ~data
      ~split_byte
      ~context
      ~batch
      ~bucket
      ~capacity
      ~steps
      ~peak
      ~seed
      ~log_every
      ~eval_every:(Option.value eval_every ~default:((steps + 9) / 10))
      ~eval_batches
;;

let () = Command_unix.run command
