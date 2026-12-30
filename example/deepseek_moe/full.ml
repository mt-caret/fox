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

let window ~tokens ~(config : Model.Config.t) =
  In_channel.with_file tokens ~f:(fun channel ->
    let ids =
      Iarray.init (config.context + 1) ~f:(fun i ->
        let id =
          match In_channel.input_line channel with
          | Some line -> Int.of_string line
          | None -> raise_s [%message "Missing next-token ID" (i : int)]
        in
        if id < 0 || id >= config.vocabulary
        then raise_s [%message "Invalid token" (i : int) (id : int)];
        id)
    in
    Tensor.indices ids
    |> Tensor.reshape ~dims:[: 1; config.context + 1 :]
    |> Value.of_tensor)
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

let train ~tokens ~layers ~time ~seed ~steps ~memory_fraction ~learning_rate ~checkpoint =
  let reference = Model.Config.deepseek_moe_16b in
  if layers < 2 || layers > reference.layers || time < 2 || time > reference.context
  then invalid_arg "Expected 2 to 28 layers and a sequence length from 2 to 4096";
  if steps < 2 || not (Float.is_finite learning_rate && Float.(learning_rate > 0.))
  then invalid_arg "Expected at least two steps and a positive finite learning rate";
  let config =
    { reference with layers; context = time; fused_attention = true; checkpoint }
  in
  let ~total, ~active = Model.Config.parameter_counts config in
  let batch = window ~tokens ~config in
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
  let batch = Fox_jit.device_put ~client batch in
  Exn.protect
    ~finally:(fun () -> Fox_jit.release batch)
    ~f:(fun () ->
      let start = now () in
      let params = ref (Model.create_on_device ~client ~config ~seed) in
      Exn.protect
        ~finally:(fun () -> List.iter (leaves !params) ~f:Fox_jit.release)
        ~f:(fun () ->
          printf "init_s=%.3f resident_gib=%s\n%!" (now () -. start) (resident client);
          let first = ref Float.nan in
          for step = 1 to steps do
            let start = now () in
            let ~params:next, ~loss = update !params batch in
            params := next;
            let objective =
              Exn.protect
                ~finally:(fun () -> Fox_jit.release loss)
                ~f:(fun () -> Value.to_float_exn loss)
            in
            printf
              "step=%d objective=%.6f update_s=%.4f resident_gib=%s donations=%d \
               uploads=%d downloads=%d\n\
               %!"
              step
              objective
              (now () -. start)
              (resident client)
              (Transfers.donations transfers)
              (Transfers.uploads transfers)
              (Transfers.downloads transfers);
            if not (Float.is_finite objective)
            then failwith "Nonfinite training objective";
            if step = 1 then first := objective;
            if step = steps && Float.(objective >= !first)
            then failwith "Same-batch training objective did not improve"
          done))
;;

let command =
  Command.basic ~summary:"Run reference-width DeepSeekMoE SGD on one fixed CUDA batch"
  @@
  let%map_open.Command tokens =
    flag "-tokens" (required string) ~doc:"PATH IDs, one per line"
  and layers =
    flag "-layers" (required int) ~doc:"N 28 for the full model, 2 for a rehearsal"
  and time = flag "-time" (optional_with_default 4096 int) ~doc:"N Tokens per update"
  and seed = flag "-seed" (optional_with_default 42 int) ~doc:"INT Initializer seed"
  and steps = flag "-steps" (optional_with_default 3 int) ~doc:"N Same-batch updates"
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
      ~memory_fraction
      ~learning_rate
      ~checkpoint:(not keep_activations)
;;

let () = Command_unix.run command
