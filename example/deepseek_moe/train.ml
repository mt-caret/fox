open! Core
open! Ox
open! Fox_core
open! Deepseek_moe

module Adam =
  Fox_optim.Make_with_betas
    (Model)
    (struct
      let beta1 = 0.9
      let beta2 = 0.95
    end)

module State = Adam.State

let state_spec = Fox.Spec.tree (module State)
let leaves x = State.tree_of_t x |> Value_tree.flatten

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; columns ]]
    ; learning_rate : Value.t [@shape []]
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]
end

let%fox update
  ~(config : (Model.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(routing : (Model.Routing.t[@static]))
  ((~params, ..) as state : (State.t[@fox.spec state_spec]))
  ({ windows; learning_rate; first_moment; second_moment } : Batch.t)
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let ~ids, ~targets = (Model.split ~time:config.context [@fox]) windows in
  let%fox objective (model : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config ~routing ~bf16 [@fox]) ~targets model ids
  in
  let ~gradient, ~value:loss = (Fox.grad_and_value objective [@fox]) params in
  let gradients = (Adam.clip_by_global_norm ~max_norm:1. [@fox]) gradient in
  let corrections = ~first_moment, ~second_moment in
  let state =
    (Adam.adamw ~weight_decay:0.1 () [@fox]) ~learning_rate ~corrections ~gradients state
  in
  ~state, ~loss
;;

(* Draw a new four-token pattern for each row. After the first four positions a causal
   model can predict the next token by looking back one period. *)
let patterns ~vocabulary ~batch_size ~context ~seed ~split ~step =
  let stream =
    match split with
    | `Train -> 0
    | `Validation -> 1
  in
  let rng = Random.State.make [| seed; stream; step |] in
  Tensor.Typed.I64.init_rows ~rows:batch_size ~columns:(context + 1) ~f:(fun ~row:_ ->
    let period = Iarray.init 4 ~f:(fun _ -> Random.State.int rng vocabulary) in
    fun ~column -> I64.of_int period.:(column % 4))
  |> Value.of_typed_tensor
;;

let rate ~peak ~steps ~step =
  let warmup = Int.max 1 (steps / 50) in
  if step <= warmup
  then peak *. Float.of_int step /. Float.of_int warmup
  else if step * 10 <= steps * 8
  then peak
  else if step * 10 <= steps * 9
  then peak *. 0.316
  else peak *. 0.316 *. 0.316
;;

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let scalar x =
  let value = Value.to_float_exn x in
  if not (Float.is_finite value) then raise_s [%message "Non-finite loss" (value : float)];
  value
;;

let train
  ~cuda
  ~size
  ~bf16
  ~fused_attention
  ~shakespeare
  ~steps
  ~batch_size
  ~block_size
  ~ragged
  ~dense_baseline
  ~peak
  ~eval_interval
  ~eval_iters
  ~seed
  ~check
  =
  let wall_start = now () in
  if Option.is_some (Sys.getenv "OPENXLA_NUM_PROCESSES")
  then invalid_arg "This trainer uses a single device. Run directly without openxla-run";
  if fused_attention && not (cuda && bf16)
  then invalid_arg "-fused-attention requires -cuda and -bf16";
  if Option.is_some dense_baseline && (ragged || Option.is_some block_size)
  then invalid_arg "-dense does not use -ragged or -block-size";
  let routing = Model.Routing.of_flags ~cuda ~ragged ~block_size ~default:16 in
  let block_size = Model.Routing.block_size routing in
  let ~name, ~create, ~default_peak =
    match size with
    | `Tiny -> ~name:"tiny", ~create:Model.Config.tiny, ~default_peak:0.003
    | `Medium -> ~name:"medium", ~create:Model.Config.medium, ~default_peak:0.0006
  in
  let peak = Option.value peak ~default:default_peak in
  if List.exists [ steps; batch_size; block_size; eval_interval; eval_iters ] ~f:(fun i ->
       i <= 0)
     || not (Float.is_finite peak && Float.(peak > 0.))
  then invalid_arg "Use positive counts and a finite, positive peak learning rate";
  let vocabulary, windows =
    match shakespeare with
    | true ->
      let data = Nano_data.load_shakespeare () in
      ( Nano_data.vocabulary data
      , fun ~context ~split ~step ->
          Nano_data.batch data ~batch_size ~seed ~context ~split ~step )
    | false -> 32, patterns ~vocabulary:32 ~batch_size ~seed
  in
  let config = { (create ~vocabulary) with fused_attention } in
  let config =
    match dense_baseline with
    | Some `Wide -> Model.Config.wider config
    | None -> config
    | Some ((`Active | `Total) as budget) -> { config with dense_baseline = Some budget }
  in
  let windows = windows ~context:config.context in
  let client = if cuda then Openxla.Client.gpu () else Openxla.Client.cpu () in
  let ~total, ~active = Model.Config.parameter_counts config in
  let architecture =
    match Model.Config.baseline_width config with
    | None -> sprintf "moe block=%d ragged=%b" block_size ragged
    | Some width -> sprintf "dense middle=%d" width
  in
  printf
    "DeepSeekMoE %s  %s  %s  total=%d active=%d batch=%d context=%d width=%d heads=%d %s \
     seed=%d bf16=%b fused_attention=%b lr=%g\n\
     %!"
    name
    (Openxla.Client.device_kind client)
    (if shakespeare then "Shakespeare" else "patterns")
    total
    active
    batch_size
    config.context
    config.width
    config.heads
    architecture
    seed
    bf16
    fused_attention
    peak;
  let update =
    Fox.jit
      ~client
      ~pack_scalars:true
      ~donate:(fun (state, _) -> leaves state)
      (update ~config ~bf16 ~routing)
  in
  let evaluate = Fox.jit ~client ~result:`Host (Model.evaluate ~config ~bf16 ~routing) in
  let validation =
    Iarray.init eval_iters ~f:(fun step -> windows ~split:`Validation ~step)
  in
  let validate params =
    let ~ce, ~aux =
      Iarray.fold validation ~init:(~ce:0., ~aux:0.) ~f:(fun (~ce, ~aux) batch ->
        let ~cross_entropy, ~balance = evaluate params batch in
        ~ce:(ce +. scalar cross_entropy), ~aux:(aux +. scalar balance))
    in
    let average x = x /. Float.of_int eval_iters in
    ~ce:(average ce), ~balance:(average aux)
  in
  let state =
    Model.create ~config ~seed
    |> Adam.init
    |> Gpt.Device_state.upload (module State) ~client
    |> ref
  in
  Exn.protect
    ~finally:(fun () -> List.iter (leaves !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      let ~ce:initial, ~balance = validate (State.params !state) in
      printf
        "step=0 validation_ce=%.5f mean_balance=%.5f wall_s=%.4f\n%!"
        initial
        balance
        (now () -. wall_start);
      let training = ref 0. in
      let elapsed = ref 0. in
      let measured = ref 0 in
      for step = 1 to steps do
        let start = now () in
        let learning_rate = Value.of_float ~type_:Float32 (rate ~peak ~steps ~step) in
        let ~first_moment, ~second_moment = Adam.corrections ~type_:Float32 ~step () in
        let batch : Batch.t =
          { windows = windows ~split:`Train ~step
          ; learning_rate
          ; first_moment
          ; second_moment
          }
        in
        let ~state:next, ~loss = update !state batch in
        state := next;
        let objective =
          Exn.protect ~finally:(fun () -> Fox_jit.release loss) ~f:(fun () -> scalar loss)
        in
        let duration = now () -. start in
        training := !training +. duration;
        if step > 1
        then (
          elapsed := !elapsed +. duration;
          Int.incr measured);
        if step = steps || step % eval_interval = 0
        then (
          let ~ce, ~balance = validate (State.params !state) in
          printf
            "step=%d training_objective=%.5f validation_ce=%.5f mean_balance=%.5f \
             tokens=%d training_s=%.4f steady_s=%.4f wall_s=%.4f\n\
             %!"
            step
            objective
            ce
            balance
            (step * batch_size * config.context)
            !training
            !elapsed
            (now () -. wall_start);
          if check && step = steps && Float.(ce >= initial)
          then
            raise_s
              [%message "Validation loss did not decrease" (initial : float) (ce : float)])
      done;
      if !measured > 0
      then
        printf
          "updates=%d tokens/s=%.0f (excluding first update and evaluation)\n%!"
          !measured
          (Float.of_int (!measured * batch_size * config.context) /. !elapsed))
;;

let command =
  Command.basic ~summary:"Train a small DeepSeekMoE decoder on a single device"
  @@
  let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use the first CUDA device"
  and size =
    let size =
      Arg_type.create (function
        | "tiny" -> `Tiny
        | "medium" -> `Medium
        | _ -> invalid_arg "Expected tiny or medium")
    in
    flag
      "-size"
      (optional_with_default `Tiny size)
      ~doc:"tiny|medium Model size (default tiny)"
  and bf16 = flag "-bf16" no_arg ~doc:" Compute projections with Bfloat16 operands"
  and shakespeare =
    flag "-shakespeare" no_arg ~doc:" Use Tiny Shakespeare instead of repeating patterns"
  and steps = flag "-steps" (optional_with_default 600 int) ~doc:"N Training updates"
  and batch_size =
    flag "-batch-size" (optional_with_default 8 int) ~doc:"N Sequences per update"
  and fused_attention =
    flag "-fused-attention" no_arg ~doc:" Use packed BF16 causal attention on CUDA"
  and ragged = flag "-ragged" no_arg ~doc:" Use unpadded CUDA grouped products"
  and dense_baseline =
    let budget =
      Arg_type.create (function
        | "active" -> `Active
        | "total" -> `Total
        | "wide" -> `Wide
        | _ -> invalid_arg "Expected active, total or wide")
    in
    flag
      "-dense"
      (optional budget)
      ~doc:"active|total|wide Match the MoE parameter count with dense layers"
  and block_size =
    flag "-block-size" (optional int) ~doc:"N Routed rows per matrix (default 16)"
  and eval_interval =
    flag
      "-eval-interval"
      (optional_with_default 100 int)
      ~doc:"N Updates between evaluations"
  and eval_iters =
    flag "-eval-iters" (optional_with_default 16 int) ~doc:"N Fixed validation batches"
  and peak =
    flag
      "-learning-rate"
      (optional float)
      ~doc:"RATE Peak learning rate (tiny 0.003, medium 0.0006)"
  and seed = flag "-seed" (optional_with_default 42 int) ~doc:"INT Model and data seed"
  and check = flag "-check" no_arg ~doc:" Require lower final validation cross-entropy" in
  fun () ->
    train
      ~cuda
      ~size
      ~bf16
      ~fused_attention
      ~shakespeare
      ~steps
      ~batch_size
      ~block_size
      ~ragged
      ~dense_baseline
      ~peak
      ~eval_interval
      ~eval_iters
      ~seed
      ~check
;;

let () = Command_unix.run command
