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

let%fox split ~(time : (int[@static])) (windows : (Value.t[@shape [ batch; time + 1 ]]))
  : ids:(Value.t[@shape [ batch; time ]]) * targets:(Value.t[@shape [ batch; time ]])
  =
  let ids = Value.slice windows ~dim:1 ~start:0 ~stop:time in
  let targets = Value.slice windows ~dim:1 ~start:1 ~stop:(time + 1) in
  ~ids, ~targets
;;

let%fox update
  ~(config : (Model.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(routing : (Model.Routing.t[@static]))
  ((~params, ..) as state : (State.t[@fox.spec state_spec]))
  ({ windows; learning_rate; first_moment; second_moment } : Batch.t)
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let ~ids, ~targets = (split ~time:config.context [@fox]) windows in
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

let%fox evaluate
  ~(config : (Model.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(routing : (Model.Routing.t[@static]))
  (params : Model.t)
  (windows : (Value.t[@shape [ batch; columns ]]))
  : cross_entropy:(Value.t[@shape []]) * balance:(Value.t[@shape []])
  =
  let ~ids, ~targets = (split ~time:config.context [@fox]) windows in
  let ~logits, ~balance = (Model.forward ~config ~routing ~bf16 [@fox]) params ids in
  let cross_entropy = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
  ~cross_entropy, ~balance:(Value.scale balance (1. /. Float.of_int (config.layers - 1)))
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
  ~bf16
  ~fused_attention
  ~shakespeare
  ~steps
  ~batch_size
  ~block_size
  ~ragged
  ~peak
  ~eval_interval
  ~eval_iters
  ~seed
  ~check
  =
  if Option.is_some (Sys.getenv "OPENXLA_NUM_PROCESSES")
  then invalid_arg "This trainer uses a single device. Run directly without openxla-run";
  if fused_attention && not (cuda && bf16)
  then invalid_arg "-fused-attention requires -cuda and -bf16";
  let routing = Model.Routing.of_flags ~cuda ~ragged ~block_size ~default:16 in
  let block_size = Model.Routing.block_size routing in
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
  let config = { (Model.Config.tiny ~vocabulary) with fused_attention } in
  let windows = windows ~context:config.context in
  let client = if cuda then Openxla.Client.gpu () else Openxla.Client.cpu () in
  let ~total, ~active = Model.Config.parameter_counts config in
  printf
    "DeepSeekMoE tiny  %s  %s  total=%d active=%d batch=%d context=%d block=%d ragged=%b \
     seed=%d bf16=%b fused_attention=%b\n\
     %!"
    (Openxla.Client.device_kind client)
    (if shakespeare then "Shakespeare" else "patterns")
    total
    active
    batch_size
    config.context
    block_size
    ragged
    seed
    bf16
    fused_attention;
  let update =
    Fox.jit
      ~client
      ~pack_scalars:true
      ~donate:(fun (state, _) -> leaves state)
      (update ~config ~bf16 ~routing)
  in
  let evaluate = Fox.jit ~client ~result:`Host (evaluate ~config ~bf16 ~routing) in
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
      printf "step=0 validation_ce=%.5f mean_balance=%.5f\n%!" initial balance;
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
        if step > 1
        then (
          elapsed := !elapsed +. (now () -. start);
          Int.incr measured);
        if step = steps || step % eval_interval = 0
        then (
          let ~ce, ~balance = validate (State.params !state) in
          printf
            "step=%d training_objective=%.5f validation_ce=%.5f mean_balance=%.5f\n%!"
            step
            objective
            ce
            balance;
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
  and bf16 = flag "-bf16" no_arg ~doc:" Compute projections with Bfloat16 operands"
  and shakespeare =
    flag "-shakespeare" no_arg ~doc:" Use Tiny Shakespeare instead of repeating patterns"
  and steps = flag "-steps" (optional_with_default 600 int) ~doc:"N Training updates"
  and batch_size =
    flag "-batch-size" (optional_with_default 8 int) ~doc:"N Sequences per update"
  and fused_attention =
    flag "-fused-attention" no_arg ~doc:" Use packed BF16 causal attention on CUDA"
  and ragged = flag "-ragged" no_arg ~doc:" Use unpadded CUDA grouped products"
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
      (optional_with_default 0.003 float)
      ~doc:"RATE Peak learning rate"
  and seed = flag "-seed" (optional_with_default 42 int) ~doc:"INT Model and data seed"
  and check = flag "-check" no_arg ~doc:" Require lower final validation cross-entropy" in
  fun () ->
    train
      ~cuda
      ~bf16
      ~fused_attention
      ~shakespeare
      ~steps
      ~batch_size
      ~block_size
      ~ragged
      ~peak
      ~eval_interval
      ~eval_iters
      ~seed
      ~check
;;

let () = Command_unix.run command
