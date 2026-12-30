open! Core
open! Ox
open! Fox_core
open! Deepseek_moe
module Optim = Fox_optim.Make (Model)
module Transfers = Fox_jit.Transfers

let leaves params = Model.tree_of_t params |> Value_tree.flatten

let%fox update
  ~(config : (Model.Config.t[@static]))
  ~(learning_rate : (float[@static]))
  (params : Model.t)
  (windows : (Value.t[@shape [ 1; columns ]]))
  : params:Model.t * loss:(Value.t[@shape []])
  =
  let ~ids, ~targets = (Model.split ~time:config.context [@fox]) windows in
  let%fox objective (model : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config ~routing:Ragged ~bf16:true [@fox]) ~targets model ids
  in
  let ~gradient, ~value:loss = (Fox.grad_and_value objective [@fox]) params in
  let gradients = (Optim.clip_by_global_norm ~max_norm:1. [@fox]) gradient in
  let learning_rate = Value.of_float ~type_:Float32 learning_rate in
  let params = (Optim.sgd [@fox]) ~learning_rate ~gradients params in
  ~params, ~loss
;;

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let resident client =
  match Openxla.Client.bytes_in_use client with
  | None -> "unknown"
  | Some n -> sprintf "%.3f" (Int64.to_float n /. 0x1p30)
;;

let train
  ~tokens
  ~layers
  ~time
  ~seed
  ~steps
  ~epoch
  ~eval_interval
  ~memory_fraction
  ~learning_rate
  ~checkpoint
  =
  let wall_start = now () in
  let reference = Model.Config.deepseek_moe_16b in
  if layers < 2 || layers > reference.layers || time < 2 || time > reference.context
  then invalid_arg "Expected 2 to 28 layers and a sequence length from 2 to 4096";
  if eval_interval <= 0
     || not (Float.is_finite learning_rate && Float.(learning_rate > 0.))
  then
    invalid_arg
      "Expected a positive validation interval and a positive finite learning rate";
  let config =
    { reference with layers; context = time; fused_attention = true; checkpoint }
  in
  let ~total, ~active = Model.Config.parameter_counts config in
  let schedule =
    match epoch, steps with
    | true, Some _ -> invalid_arg "-steps and -epoch are mutually exclusive"
    | true, None -> `Epoch (Corpus.epoch ~path:tokens ~config)
    | false, steps ->
      let steps = Option.value steps ~default:3 in
      if steps < 2 then invalid_arg "Expected at least two same-batch updates";
      `Fixed (Corpus.first ~path:tokens ~config, steps)
  in
  let client = Openxla.Client.gpu ~memory_fraction ~preallocate:true () in
  printf
    "DeepSeekMoE %s layers=%d time=%d total=%d active=%d seed=%d lr=%g checkpoint=%b\n%!"
    (Openxla.Client.device_kind client)
    layers
    time
    total
    active
    seed
    learning_rate
    checkpoint;
  let transfers = Transfers.create () in
  let update =
    Fox.jit
      ~client
      ~transfers
      ~donate:(fun (params, _) -> leaves params)
      (update ~config ~learning_rate)
  in
  let start = now () in
  let params = ref (Model.create_on_device ~client ~config ~seed) in
  let training_s = ref 0. in
  let steady_s = ref 0. in
  let run ~step batch =
    let start = now () in
    let ~params:next, ~loss = update !params batch in
    params := next;
    let objective =
      Exn.protect
        ~finally:(fun () -> Fox_jit.release loss)
        ~f:(fun () -> Value.to_float_exn loss)
    in
    let elapsed = now () -. start in
    training_s := !training_s +. elapsed;
    if step > 1 then steady_s := !steady_s +. elapsed;
    printf
      "step=%d objective=%.6f update_s=%.4f resident_gib=%s donations=%d uploads=%d \
       downloads=%d\n\
       %!"
      step
      objective
      elapsed
      (resident client)
      (Transfers.donations transfers)
      (Transfers.uploads transfers)
      (Transfers.downloads transfers);
    if not (Float.is_finite objective) then failwith "Nonfinite training objective";
    objective
  in
  Exn.protect
    ~finally:(fun () -> List.iter (leaves !params) ~f:Fox_jit.release)
    ~f:(fun () ->
      printf "init_s=%.3f resident_gib=%s\n%!" (now () -. start) (resident client);
      match schedule with
      | `Fixed (batch, steps) ->
        let batch = Fox_jit.device_put ~client batch in
        Exn.protect
          ~finally:(fun () -> Fox_jit.release batch)
          ~f:(fun () ->
            let first = run ~step:1 batch in
            for step = 2 to steps do
              let objective = run ~step batch in
              if step = steps && Float.(objective >= first)
              then failwith "Same-batch training objective did not improve"
            done)
      | `Epoch (~training, ~validation) ->
        let evaluate =
          Fox.jit
            ~client
            ~result:`Host
            (Model.evaluate ~config ~bf16:true ~routing:Ragged)
        in
        let steps = Iarray.length training in
        let count = Iarray.length validation in
        let score ~step =
          let sum =
            Iarray.fold validation ~init:0. ~f:(fun acc batch ->
              let ~cross_entropy, ~balance:_ = evaluate !params batch in
              acc +. Value.to_float_exn cross_entropy)
          in
          let ce = sum /. Float.of_int count in
          printf
            "step=%d tokens=%d validation_ce=%.6f training_s=%.4f steady_s=%.4f \
             wall_s=%.4f\n\
             %!"
            step
            (step * time)
            ce
            !training_s
            !steady_s
            (now () -. wall_start);
          if not (Float.is_finite ce) then failwith "Nonfinite validation loss";
          ce
        in
        printf "training_windows=%d validation_windows=%d\n%!" steps count;
        let initial = score ~step:0 in
        Iarray.iteri training ~f:(fun i batch ->
          let step = i + 1 in
          ignore (run ~step batch : float);
          if step = steps || step % eval_interval = 0
          then (
            let ce = score ~step in
            if step = steps && Float.(ce >= initial)
            then failwith "Validation cross-entropy did not improve")))
;;

let command =
  Command.basic ~summary:"Run reference-width DeepSeekMoE SGD on CUDA"
  @@
  let%map_open.Command tokens =
    flag "-tokens" (required string) ~doc:"PATH IDs, one per line"
  and layers =
    flag "-layers" (required int) ~doc:"N 28 for the full model, 2 for a rehearsal"
  and time = flag "-time" (optional_with_default 4096 int) ~doc:"N Tokens per update"
  and seed = flag "-seed" (optional_with_default 42 int) ~doc:"INT Initializer seed"
  and steps = flag "-steps" (optional int) ~doc:"N Same-batch updates (default 3)"
  and epoch =
    flag
      "-epoch"
      no_arg
      ~doc:" Train one pass over the first 90% of the IDs and evaluate the rest"
  and eval_interval =
    flag
      "-eval-interval"
      (optional_with_default 12 int)
      ~doc:"N Updates between validation passes with -epoch"
  and keep_activations =
    flag "-keep-activations" no_arg ~doc:" Save sparse intermediates for backpropagation"
  and memory_fraction =
    flag
      "-memory-fraction"
      (optional_with_default 0.8 float)
      ~doc:"F Fraction of the device to reserve"
  and learning_rate =
    flag "-learning-rate" (optional_with_default 0.01 float) ~doc:"RATE SGD step size"
  in
  fun () ->
    train
      ~tokens
      ~layers
      ~time
      ~seed
      ~steps
      ~epoch
      ~eval_interval
      ~memory_fraction
      ~learning_rate
      ~checkpoint:(not keep_activations)
;;

let () = Command_unix.run command
