open! Core
open! Ox
open! Fox_core
open! Nano_model
module Candidate_set = Gpt.Candidate_set

module Shakespeare_betas = struct
  let beta1 = 0.9
  let beta2 = 0.99
end

module Gpt2_betas = struct
  let beta1 = 0.9
  let beta2 = 0.95
end

module Opt = Fox_optim.Make_with_betas (Network) (Shakespeare_betas)
module Gpt2_opt = Fox_optim.Make_with_betas (Network) (Gpt2_betas)
module Shakespeare_muon = Muon_model.Make (Shakespeare_betas)
module Gpt2_muon = Muon_model.Make (Gpt2_betas)

module State = struct
  module Tree = struct
    type t =
      | Adamw of Opt.State.t
      | Muon of Muon_model.t

    (* Preserve the existing three-field AdamW checkpoint. Wrap the mixed optimizer in a
       distinct node so a checkpoint cannot change algorithms. *)
    let tree_of_t = function
      | Adamw state -> Opt.State.tree_of_t state
      | Muon state ->
        Value_tree.node (String.Map.singleton "muon" (Muon_model.tree_of_t state))
    ;;

    let t_of_tree tree =
      match Value_tree.num_children_exn tree with
      | 1 -> Muon (Muon_model.t_of_tree (Value_tree.get_exn tree "muon"))
      | _ -> Adamw (Opt.State.t_of_tree tree)
    ;;
  end

  include Tree

  let params = function
    | Adamw state -> Opt.State.params state
    | Muon state -> Muon_model.params state
  ;;

  let with_params state ~params =
    match state with
    | Adamw (~params:_, ~first_moment, ~second_moment) ->
      Adamw (~params, ~first_moment, ~second_moment)
    | Muon state -> Muon (Muon_model.with_params state ~params)
  ;;

  let shardable_exn = function
    | Adamw state -> state
    | Muon _ -> invalid_arg "Muon requires whole matrices, incompatible with flat shards"
  ;;

  let upload ~client ~shard_optimizer state =
    if shard_optimizer
    then (
      let state = shardable_exn state in
      let replicas = Openxla.Client.device_count client in
      Fox_jit.device_put_sharded (module Opt.State) ~client (fun ~replica ->
        Opt.Sharded.of_state state ~replica ~replicas)
      |> Iarray.map ~f:(fun state -> Adamw state))
    else Fox_jit.device_put_replicated (module Tree) ~client state
  ;;

  let for_checkpoint ~client ~shard_optimizer =
    if shard_optimizer
    then (
      let gather = Opt.Sharded.gather ~client in
      fun states ->
        Iarray.map states ~f:shardable_exn |> gather |> Option.map ~f:(fun s -> Adamw s))
    else
      fun states ->
      if Openxla.Client.process_index client = 0 then Some states.:(0) else None
  ;;
end

let init ?muon_lr params =
  match muon_lr with
  | None -> State.Adamw (Opt.init params)
  | Some peak ->
    if not (Float.is_finite peak && Float.(peak > 0.))
    then invalid_arg "-muon-lr must be finite and positive";
    State.Muon (Muon_model.init params)
;;

let state_spec = Fox.Spec.tree (module State)

module Preset = struct
  type t =
    | Shakespeare
    | Gpt2
    | Gpt2_short of
        { steps : int
        ; warmup_steps : int
        ; peak : float
        }
  [@@deriving sexp_of]

  let steps = function
    | Shakespeare -> 5000
    | Gpt2 -> 600_000
    | Gpt2_short { steps; _ } -> steps
  ;;

  let peak = function
    | Shakespeare -> 1e-3
    | Gpt2 -> 6e-4
    | Gpt2_short { peak; _ } -> peak
  ;;

  let warmup_steps = function
    | Shakespeare -> 100
    | Gpt2 -> 2000
    | Gpt2_short { warmup_steps; _ } -> warmup_steps
  ;;

  let rate t ~step =
    (* nanoGPT indexes the cosine schedule from zero, Adam updates from one. *)
    let step = step - 1 in
    let warmup_steps = warmup_steps t in
    let peak = peak t in
    let final =
      match t with
      | Shakespeare -> 1e-4
      | Gpt2 -> 6e-5
      | Gpt2_short _ -> peak /. 10.
    in
    (* The reference schedule has one extra step. A short schedule reaches its floor on
       the requested final update. *)
    let steps =
      match t with
      | Shakespeare | Gpt2 -> steps t + 1
      | Gpt2_short { steps; _ } -> steps
    in
    if step < warmup_steps
    then peak *. Float.of_int (step + 1) /. Float.of_int (warmup_steps + 1)
    else Fox_optim.cosine_decay ~warmup_steps ~steps ~peak ~final ~step
  ;;
end

type sampling =
  { classes : int
  ; through_step : int
  }
[@@deriving sexp_of]

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; candidates :
        (Candidate_set.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tree (module Candidate_set))])
    ; key : (Value.t option[@fox.spec Fox.Spec.option Fox.Spec.scalar])
    }
  [@@deriving fox]

  let create ~dropout ~seed ~step ~replica ~windows =
    let key =
      if Float.equal dropout 0.
      then None
      else (
        let key = Fox_random.fold_in (Fox_random.key (seed + 1)) step in
        (* Preserve the single-device stream. Derive the others independently of the
           replica count so resizing a job cannot rewind the microbatch counter. *)
        let key = if replica = 0 then key else Fox_random.fold_in key replica in
        Some (Fox_random.device_key key))
    in
    { windows; key; candidates = None }
  ;;

  let sample t ~sampling ~vocabulary ~replicas ~replica ~step ~update =
    match sampling with
    | None -> t
    | Some { through_step; _ } when update > through_step -> t
    | Some { classes; _ } ->
      let candidates =
        Candidate_set.create ~vocabulary ~classes ~replicas ~replica ~step t.windows
      in
      { t with candidates = Some candidates }
  ;;
end

module Schedule = struct
  type t =
    { learning_rate : Value.t [@shape []]
    ; matrix_rate : (Value.t option[@fox.spec Fox.Spec.option Fox.Spec.scalar])
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ?muon_lr preset ~step =
    let rate = Preset.rate preset ~step in
    let learning_rate = Value.of_float ~type_:Float32 rate in
    let matrix_rate =
      Option.map muon_lr ~f:(fun peak ->
        Value.of_float ~type_:Float32 (rate *. peak /. Preset.peak preset))
    in
    let corrections =
      match preset with
      | Shakespeare -> Opt.corrections
      | Gpt2 | Gpt2_short _ -> Gpt2_opt.corrections
    in
    let ~first_moment, ~second_moment = corrections ~type_:Float32 ~step () in
    { learning_rate; matrix_rate; first_moment; second_moment }
  ;;
end

let%fox training_loss
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ?(key : (Value.t[@shape []]) option)
  ?(candidates : Candidate_set.t option)
  (weights : Network.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  : (Value.t[@shape []])
  =
  let ~ids, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
  let ~targets, ~logits =
    match candidates with
    | None -> ~targets, ~logits:((Network.forward ~config ~bf16 [@fox]) ?key weights ids)
    | Some { ids = candidate_ids; targets } ->
      let logits =
        (Network.sampled_logits ~config ~bf16 [@fox]) ?key ~candidate_ids weights ids
      in
      ~targets, ~logits
  in
  match config.online_loss with
  | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
  | true ->
    (Fox_loss.Sparse.online_cross_entropy () [@fox]) ~targets (Value.cast logits Bfloat16)
;;

let%fox objective
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ?(key : (Value.t[@shape []]) option)
  (weights : Network.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  : (Value.t[@shape []])
  =
  (training_loss ~config ~bf16 [@fox]) ?key ?candidates:None weights windows
;;

module Accumulator = struct
  type t =
    { loss : Value.t [@shape []]
    ; gradients : Network.t
    }
  [@@deriving fox]

  let leaves t = tree_of_t t |> Value_tree.flatten

  (* Sharded AdamW averages each gradient with reduce-scatter during the update.
     Replicated AdamW needs the full mean here. Both report the same global loss. *)
  let%fox synchronize ~(shard_optimizer : (bool[@static])) (t : t) : t =
    if shard_optimizer
    then { t with loss = Fox.Parallel.pmean t.loss }
    else tree_of_t t |> Value_tree.map ~f:Fox.Parallel.pmean |> t_of_tree
  ;;

  let%fox zeros (weights : Network.t) : t =
    let tree = Network.tree_of_t weights in
    let zero = Value.of_float ~type_:Float32 0. in
    let gradients =
      Value_tree.map tree ~f:(fun weight ->
        Value.broadcast zero ~dims:(Value.dims weight))
      |> Network.t_of_tree
    in
    { loss = zero; gradients }
  ;;

  let%fox add ~(previous : t) ({ loss; gradients } : t) : t =
    let tree = Network.tree_of_t gradients in
    let gradients =
      List.map2_exn
        (Value_tree.flatten (Network.tree_of_t previous.gradients))
        (Value_tree.flatten tree)
        ~f:Value.add
      |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
      |> Network.t_of_tree
    in
    { loss = Value.add previous.loss loss; gradients }
  ;;
end

let%fox differentiate
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(microbatches : (int[@static]))
  (weights : Network.t)
  ({ windows; key; candidates } : Batch.t)
  : Accumulator.t
  =
  let%fox loss (weights : Network.t) : (Value.t[@shape []]) =
    let loss = (training_loss ~config ~bf16 [@fox]) ?key ?candidates weights windows in
    if microbatches = 1
    then loss
    else Value.div loss (Value.of_float ~type_:Float32 (Float.of_int microbatches))
  in
  let ~value:loss, ~gradient:gradients = (Fox.grad_and_value loss [@fox]) weights in
  { loss; gradients }
;;

let%fox apply
  ~(shard_optimizer : (bool[@static]))
  ~(preset : (Preset.t[@static]))
  (state : (State.t[@fox.spec state_spec]))
  (gradients : Network.t)
  ({ learning_rate; matrix_rate; first_moment; second_moment } : Schedule.t)
  : (State.t[@fox.spec state_spec])
  =
  let gradients =
    if shard_optimizer
    then gradients
    else (Opt.clip_by_global_norm ~max_norm:1. [@fox]) gradients
  in
  let corrections = ~first_moment, ~second_moment in
  match state, matrix_rate with
  | State.Adamw state, None ->
    let decay_if (shape : Shape.t) = Iarray.length shape.dims >= 2 in
    let adamw =
      match preset, shard_optimizer with
      | Shakespeare, false -> Opt.adamw
      | (Gpt2 | Gpt2_short _), false -> Gpt2_opt.adamw
      | Shakespeare, true -> Opt.Sharded.adamw ~max_norm:1.
      | (Gpt2 | Gpt2_short _), true -> Gpt2_opt.Sharded.adamw ~max_norm:1.
    in
    let state =
      (adamw ~decay_if ~weight_decay:0.1 () [@fox])
        ~learning_rate
        ~corrections
        ~gradients
        state
    in
    State.Adamw state
  | State.Muon state, Some matrix_rate ->
    let update =
      match preset with
      | Shakespeare -> Shakespeare_muon.update
      | Gpt2 | Gpt2_short _ -> Gpt2_muon.update
    in
    State.Muon ((update [@fox]) ~matrix_rate ~learning_rate ~corrections ~gradients state)
  | State.Adamw _, Some _ | State.Muon _, None ->
    invalid_arg "nanoGPT: the optimizer and schedule must both use the same -muon-lr"
;;

let%fox update
  ~(shard_optimizer : (bool[@static]))
  ~(preset : (Preset.t[@static]))
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  (state : (State.t[@fox.spec state_spec]))
  (batch : Batch.t)
  (schedule : Schedule.t)
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let weights = State.params state in
  let { Accumulator.loss; gradients } =
    (differentiate ~config ~bf16 ~microbatches:1 [@fox]) weights batch
    |> (Accumulator.synchronize ~shard_optimizer [@fox])
  in
  ~state:((apply ~preset ~shard_optimizer [@fox]) state gradients schedule), ~loss
;;

let%fox accumulate
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(microbatches : (int[@static]))
  ~carry:((~weights, ~sums) : weights:Network.t * sums:Accumulator.t)
  ~(input : Batch.t)
  : carry:(weights:Network.t * sums:Accumulator.t) * output:unit
  =
  let sums =
    (differentiate ~config ~bf16 ~microbatches [@fox]) weights input
    |> (Accumulator.add [@fox]) ~previous:sums
  in
  ~carry:(~weights, ~sums), ~output:()
;;

let%fox finish
  ~(shard_optimizer : (bool[@static]))
  ~(preset : (Preset.t[@static]))
  (state : (State.t[@fox.spec state_spec]))
  (local_sums : Accumulator.t)
  (schedule : Schedule.t)
  : state:(State.t[@fox.spec state_spec]) * next:Accumulator.t * loss:(Value.t[@shape []])
  =
  let { Accumulator.loss; gradients } =
    (Accumulator.synchronize ~shard_optimizer [@fox]) local_sums
  in
  let state = (apply ~preset ~shard_optimizer [@fox]) state gradients schedule in
  let next = (Accumulator.zeros [@fox]) gradients in
  ~state, ~next, ~loss
;;

let leaves state = Value_tree.flatten (State.tree_of_t state)

let compile ?transfers ?donate ?check_indices ~client fn =
  if Openxla.Client.device_count client = 1
  then (
    let run =
      Fox.jit_uncurried ?transfers ?donate ?check_indices ~client ~dispatch:`Async fn
    in
    fun shards -> [: run shards.:(0) :])
  else Fox.pmap ?transfers ?donate ?check_indices ~client ~dispatch:`Async fn
;;

module Tail = struct
  (* The sparse tail rule in modded-nanogpt averages selected projections. Here all
     Float32 master weights get the same cadence and interpolation. *)
  let period = 4

  let%fox interpolate
    ~(previous : (Value.t[@shape dims]))
    ~(current : (Value.t[@shape dims]))
    : (Value.t[@shape dims])
    =
    Value.add previous (Value.scale (Value.sub current previous) (4. /. 53.))
  ;;

  let%fox blend ~(previous : Network.t) ~(current : Network.t) : Network.t =
    let tree = Network.tree_of_t previous in
    List.map2_exn
      (Value_tree.flatten tree)
      (Value_tree.flatten (Network.tree_of_t current))
      ~f:(fun previous current -> (interpolate [@fox]) ~previous ~current)
    |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
    |> Network.t_of_tree
  ;;

  let%fox snapshot (weights : Network.t) : Network.t = weights

  type t =
    { first_update : int
    ; mutable weights : Network.t iarray option
    ; sample :
        previous:Network.t iarray option -> current:Network.t iarray -> Network.t iarray
    }

  let weights t = t.weights
  let leaves weights = Network.tree_of_t weights |> Value_tree.flatten

  let create ~client ~first_update ~initial =
    let seed = compile ~client snapshot in
    let donate (~previous, ~current:_) = leaves previous in
    let update = compile ~client ~donate blend in
    let sample ~previous ~current =
      match previous with
      | None -> seed current
      | Some previous ->
        Iarray.map2_exn previous current ~f:(fun previous current -> ~previous, ~current)
        |> update
    in
    let weights =
      Option.map initial ~f:(Fox_jit.device_put_replicated (module Network) ~client)
    in
    { first_update; weights; sample }
  ;;

  let limit t ~completed ~count =
    let remaining =
      if completed < t.first_update
      then t.first_update - completed
      else period - ((completed - t.first_update) % period)
    in
    Int.min count remaining
  ;;

  let observe t states ~step =
    if step >= t.first_update && (step - t.first_update) % period = 0
    then (
      let current = Iarray.map states ~f:State.params in
      t.weights <- Some (t.sample ~previous:t.weights ~current))
  ;;

  let iter t ~f =
    Option.iter t.weights ~f:(fun weights ->
      Iarray.iter weights ~f:(fun params -> List.iter (leaves params) ~f))
  ;;

  let await t = iter t ~f:Fox_jit.block_until_ready
  let release t = iter t ~f:Fox_jit.release
end

let check_local_count ~expected states =
  let received = Iarray.length states in
  if received <> expected
  then
    raise_s
      [%message "Expected one state per local device" (expected : int) (received : int)]
;;

let map_replicas ~client states ~f =
  let local_devices = Openxla.Client.local_device_count client in
  check_local_count ~expected:local_devices states;
  let first = Openxla.Client.process_index client * local_devices in
  Iarray.mapi states ~f:(fun device state -> f state ~device ~replica:(first + device))
;;

let one_loss losses =
  (* Every output is the same global mean. Keep just one device owner per process. *)
  Iarray.iteri losses ~f:(fun i loss -> if i > 0 then Fox_jit.release loss);
  losses.:(0)
;;

let%fox evaluate
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  (weights : Network.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  : (Value.t[@shape []])
  =
  (objective ~config ~bf16 [@fox]) ?key:None weights windows |> Fox.Parallel.pmean
;;

let make_evaluate ~client ~config ~bf16 ~check_indices =
  let run = compile ~client ~check_indices (evaluate ~config ~bf16) in
  fun weights ~batch ->
    map_replicas ~client weights ~f:(fun params ~device:_ ~replica ->
      params, batch ~replica)
    |> run
    |> one_loss
;;

module Inputs = Treeable.Tuple2 (Batch) (Schedule)

let make_updates
  ?muon_lr
  ?sampling
  ?transfers
  ?check_indices
  ~shard_optimizer
  ~preset
  ~client
  ~config
  ~bf16
  ~seed
  ~batch
  ()
  =
  let%fox step ~(carry : (State.t[@fox.spec state_spec])) ~(input : Batch.t * Schedule.t)
    : carry:(State.t[@fox.spec state_spec]) * output:(Value.t[@shape []])
    =
    let batch, schedule = input in
    let ~state, ~loss =
      (update ~shard_optimizer ~preset ~config ~bf16 [@fox]) carry batch schedule
    in
    ~carry:state, ~output:loss
  in
  let run =
    Fox.pmap_scan ?transfers ~client ~dispatch:`Async ?check_indices ~donate:leaves step
  in
  fun states ~first_step ~count ->
    if count < 1 then invalid_arg "Expected a positive update count";
    (match sampling with
     | Some { through_step; _ }
       when first_step <= through_step && count - 1 > through_step - first_step ->
       invalid_arg "Split grouped updates at the end of sampled softmax"
     | Some _ | None -> ());
    let schedules =
      Iarray.init count ~f:(fun i ->
        Schedule.create ?muon_lr preset ~step:(first_step + i))
    in
    let outputs =
      map_replicas ~client states ~f:(fun init ~device:_ ~replica ->
        let inputs =
          Iarray.mapi schedules ~f:(fun i schedule ->
            let step = first_step + i in
            let windows = batch ~step ~replica in
            let input =
              Batch.create ~dropout:config.dropout ~seed ~step ~replica ~windows
              |> Batch.sample
                   ~sampling
                   ~vocabulary:config.vocabulary
                   ~replicas:(Openxla.Client.device_count client)
                   ~replica
                   ~step
                   ~update:step
            in
            input, schedule)
          |> Fox.stack_host (module Inputs)
        in
        ~init, ~inputs)
      |> run
    in
    let state = Iarray.map outputs ~f:(fun (~carry, ~outputs:_) -> carry) in
    let loss = Iarray.map outputs ~f:(fun (~carry:_, ~outputs) -> outputs) |> one_loss in
    ~state, ~loss
;;

let make_update
  ?(shard_optimizer = false)
  ?transfers
  ?check_indices
  ~preset
  ~client
  ~config
  ~bf16
  ~seed
  ()
  =
  let run =
    compile
      ?transfers
      ?check_indices
      ~client
      ~donate:(fun (state, _, _) -> leaves state)
      (update ~shard_optimizer ~preset ~config ~bf16)
  in
  fun states ~step ~batch ->
    let schedule = Schedule.create preset ~step in
    let outputs =
      map_replicas ~client states ~f:(fun state ~device:_ ~replica ->
        let windows = batch ~replica in
        let input = Batch.create ~dropout:config.dropout ~seed ~step ~replica ~windows in
        state, input, schedule)
      |> run
    in
    let state = Iarray.map outputs ~f:(fun (~state, ~loss:_) -> state) in
    let loss = Iarray.map outputs ~f:(fun (~state:_, ~loss) -> loss) |> one_loss in
    ~state, ~loss
;;

let with_update
  ?muon_lr
  ?sampling
  ?(shard_optimizer = false)
  ?transfers
  ?check_indices
  ~preset
  ~client
  ~config
  ~bf16
  ~microbatches
  ~seed
  ~batch
  ~initial
  ~f
  ()
  =
  if microbatches < 1 then invalid_arg "Expected a positive microbatch count";
  check_local_count ~expected:(Openxla.Client.local_device_count client) initial;
  let inputs ~step ~replica =
    Batch.create
      ~dropout:config.Network.Config.dropout
      ~seed
      ~step
      ~replica
      ~windows:(batch ~step ~replica)
    |> Batch.sample
         ~sampling
         ~vocabulary:config.vocabulary
         ~replicas:(Openxla.Client.device_count client)
         ~replica
         ~step
         ~update:(((step - 1) / microbatches) + 1)
  in
  match microbatches with
  | 1 ->
    let run =
      compile
        ?transfers
        ?check_indices
        ~client
        ~donate:(fun (state, _, _) -> leaves state)
        (update ~shard_optimizer ~preset ~config ~bf16)
    in
    f ~update:(fun states ~step ->
      let schedule = Schedule.create ?muon_lr preset ~step in
      let outputs =
        map_replicas ~client states ~f:(fun state ~device:_ ~replica ->
          state, inputs ~step ~replica, schedule)
        |> run
      in
      let state = Iarray.map outputs ~f:(fun (~state, ~loss:_) -> state) in
      let loss = Iarray.map outputs ~f:(fun (~state:_, ~loss) -> loss) |> one_loss in
      ~state, ~loss)
  | _ ->
    let carry_leaves (~weights, ~sums) =
      Value_tree.flatten (Network.tree_of_t weights) @ Accumulator.leaves sums
    in
    let add =
      Fox.pmap_scan
        ?transfers
        ?check_indices
        ~client
        ~dispatch:`Async
        ~donate:carry_leaves
        (accumulate ~config ~bf16 ~microbatches)
    in
    let apply =
      compile
        ?transfers
        ~client
        ~donate:(fun (state, sums, _) -> leaves state @ Accumulator.leaves sums)
        (finish ~shard_optimizer ~preset)
    in
    let sums =
      ref
        (compile
           ?transfers
           ~client
           Accumulator.zeros
           (Iarray.map initial ~f:State.params))
    in
    let update states ~step =
      (* Reject the entire range before the sampler or accumulator sees any of it. *)
      let schedule = Schedule.create ?muon_lr preset ~step in
      if step > Int.max_value / microbatches
      then invalid_arg "nanoGPT: microbatch number exceeds Int.max_value";
      let first = ((step - 1) * microbatches) + 1 in
      let accumulated =
        map_replicas ~client states ~f:(fun state ~device ~replica ->
          let sums = !sums.:(device) in
          let inputs =
            Iarray.init microbatches ~f:(fun i -> inputs ~step:(first + i) ~replica)
            |> Fox.stack_host (module Batch)
          in
          ~init:(~weights:(State.params state), ~sums), ~inputs)
        |> add
      in
      (* The scan consumed the original weight handles. Rejoin the returned weights with
         the moments, which stay on the device outside the scan. *)
      let outputs =
        match
          Iarray.map2_exn
            states
            accumulated
            ~f:(fun state (~carry:(~weights:params, ~sums), ~outputs:()) ->
              State.with_params state ~params, sums, schedule)
          |> apply
        with
        | outputs -> outputs
        | exception exn ->
          (* The optimizer might fail before it consumes the scan's output buffers. *)
          Iarray.iter accumulated ~f:(fun (~carry, ~outputs:()) ->
            List.iter (carry_leaves carry) ~f:Fox_jit.release);
          raise exn
      in
      sums := Iarray.map outputs ~f:(fun (~state:_, ~next, ~loss:_) -> next);
      let state = Iarray.map outputs ~f:(fun (~state, ~next:_, ~loss:_) -> state) in
      let loss =
        Iarray.map outputs ~f:(fun (~state:_, ~next:_, ~loss) -> loss) |> one_loss
      in
      ~state, ~loss
    in
    Exn.protect
      ~f:(fun () -> f ~update)
      ~finally:(fun () ->
        Iarray.iter !sums ~f:(fun sums ->
          List.iter (Accumulator.leaves sums) ~f:Fox_jit.release))
;;

let%expect_test "a short GPT-2 schedule reaches its floor on the final update" =
  let preset = Preset.Gpt2_short { steps = 7; warmup_steps = 2; peak = 0.0009 } in
  let show step =
    let rate = Float.round_significant ~significant_digits:9 (Preset.rate preset ~step) in
    print_s [%message (step : int) (rate : float)]
  in
  show 1;
  [%expect {| ((step 1) (rate 0.0003)) |}];
  show 3;
  [%expect {| ((step 3) (rate 0.0009)) |}];
  show 5;
  [%expect {| ((step 5) (rate 0.000495)) |}];
  show 7;
  [%expect {| ((step 7) (rate 9E-05)) |}]
;;

let%expect_test "Shakespeare warmup, peak and final scheduled rate" =
  let show update =
    let learning_rate =
      Float.round_significant ~significant_digits:9 (Preset.rate Shakespeare ~step:update)
    in
    print_s [%message (update : int) (learning_rate : float)]
  in
  show 1;
  [%expect {| ((update 1) (learning_rate 9.9009901E-06)) |}];
  show 100;
  [%expect {| ((update 100) (learning_rate 0.00099009901)) |}];
  show 101;
  [%expect {| ((update 101) (learning_rate 0.001)) |}];
  show 5000;
  [%expect {| ((update 5000) (learning_rate 0.000100000092)) |}];
  show 5001;
  [%expect {| ((update 5001) (learning_rate 0.0001)) |}]
;;

let%expect_test "dropout keys depend on the global replica and restart at the saved step" =
  let windows =
    Tensor.indices [: 0; 1 :] |> Tensor.reshape ~dims:[: 1; 2 :] |> Value.of_tensor
  in
  let show ~step =
    let keys =
      Iarray.init 2 ~f:(fun replica ->
        let batch = Batch.create ~dropout:0.2 ~seed:1337 ~step ~replica ~windows in
        Option.value_exn batch.key)
    in
    print_s [%message (step : int) (keys : Value.t iarray)]
  in
  show ~step:1;
  [%expect
    {|
    ((step 1)
     (keys
      ((Tensor -6586558885556985363 Int64) (Tensor -6249381301442850912 Int64))))
    |}];
  show ~step:2;
  [%expect
    {|
    ((step 2)
     (keys
      ((Tensor -8445134577055211810 Int64) (Tensor 8674089387452101247 Int64))))
    |}];
  show ~step:1;
  [%expect
    {|
    ((step 1)
     (keys
      ((Tensor -6586558885556985363 Int64) (Tensor -6249381301442850912 Int64))))
    |}]
;;

module%test _ = struct
  let fixed_window () =
    let config : Network.Config.t =
      { context = 4
      ; width = 8
      ; heads = 2
      ; layers = 1
      ; vocabulary = 3
      ; fused_attention = false
      ; fused_layer_norm = false
      ; bf16_residual = false
      ; tanh_gelu = false
      ; online_loss = false
      ; dropout = 0.
      }
    in
    let seed = 1337 in
    let state = Network.create ~config ~seed |> init in
    let windows =
      Tensor.indices [: 0; 1; 2; 1; 0 :]
      |> Tensor.reshape ~dims:[: 1; 5 :]
      |> Value.of_tensor
    in
    ~config, ~seed, ~state, ~windows
  ;;

  let%expect_test "grouped updates sample only at the requested steps on both replicas" =
    let ~config:_, ~seed:_, ~state, ~windows:_ = fixed_window () in
    let client = Openxla.Client.cpus ~count:2 in
    let tail = Tail.create ~client ~first_update:3 ~initial:None in
    let params x =
      State.params state
      |> Network.tree_of_t
      |> Value_tree.map ~f:(fun w ->
        Tensor.init Float32 ~dims:(Value.dims w) ~f:(fun _ -> Float32.of_float x)
        |> Value.of_tensor)
      |> Network.t_of_tree
    in
    let show ~completed ~count ~live =
      let step = completed + Tail.limit tail ~completed ~count in
      let states = State.upload ~client ~shard_optimizer:false (init (params live)) in
      Tail.observe tail states ~step;
      Iarray.iter states ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release);
      let averages =
        Option.map (Tail.weights tail) ~f:(fun replicas ->
          Iarray.map replicas ~f:(fun model ->
            Tail.leaves model
            |> List.map ~f:(fun value ->
              let origin = Iarray.map (Value.dims value) ~f:(fun _ -> 0) in
              Tensor.get_exn Float32 (Value.to_tensor_exn value) origin
              |> Float32.to_float)
            |> List.dedup_and_sort ~compare:Float.compare))
      in
      print_s [%message (step : int) (live : float) (averages : float list iarray option)]
    in
    show ~completed:0 ~count:1 ~live:1.;
    [%expect {| ((step 1) (live 1) (averages ())) |}];
    show ~completed:1 ~count:8 ~live:3.;
    [%expect {| ((step 3) (live 3) (averages (((3) (3))))) |}];
    show ~completed:3 ~count:2 ~live:19.;
    [%expect {| ((step 5) (live 19) (averages (((3) (3))))) |}];
    show ~completed:5 ~count:8 ~live:56.;
    [%expect {| ((step 7) (live 56) (averages (((7) (7))))) |}];
    Tail.release tail
  ;;

  let%expect_test "including the full vocabulary in a new order preserves the tied \
                   gradient"
    =
    let ~config, ~seed:_, ~state, ~windows = fixed_window () in
    let params = State.params state in
    let run ?candidates () =
      let%fox loss (weights : Network.t) : (Value.t[@shape []]) =
        (training_loss ~config ~bf16:false [@fox]) ?candidates weights windows
      in
      Fox.jit ~result:`Host (Fox.grad_and_value loss) params
    in
    let ~value:full, ~gradient:reference = run () in
    let candidates =
      Candidate_set.create ~vocabulary:3 ~classes:3 ~replica:0 ~replicas:1 ~step:1 windows
    in
    let ~value:permuted, ~gradient = run ~candidates () in
    let tensors w =
      Network.tree_of_t w |> Value_tree.flatten |> List.map ~f:Value.to_tensor_exn
    in
    let agreement =
      List.for_all2_exn (tensors reference) (tensors gradient) ~f:Tensor.allclose
    in
    let rounded x = Value.to_float_exn x |> Float.round_decimal ~decimal_digits:5 in
    print_s
      [%message (rounded full : float) (rounded permuted : float) (agreement : bool)];
    [%expect
      {| (("rounded full" 1.12423) ("rounded permuted" 1.12423) (agreement true)) |}]
  ;;

  let%expect_test "a sampled device loop switches once, and evaluation always uses every \
                   class"
    =
    let ~config, ~seed, ~state:_, ~windows = fixed_window () in
    let config = { config with vocabulary = 11 } in
    let client = Openxla.Client.cpu () in
    let initial =
      Network.create ~config ~seed |> init |> State.upload ~client ~shard_optimizer:false
    in
    let evaluate = make_evaluate ~client ~config ~bf16:false ~check_indices:true in
    let read x =
      let loss = Value.to_float_exn x in
      Fox_jit.release x;
      Float.round_decimal ~decimal_digits:5 loss
    in
    with_update
      ~sampling:{ classes = 5; through_step = 1 }
      ~client
      ~config
      ~bf16:false
      ~microbatches:2
      ~seed
      ~initial
      ~preset:Gpt2
      ~batch:(fun ~step:_ ~replica:_ -> windows)
      ~f:(fun ~update ->
        let run states ~step =
          let validation =
            evaluate (Iarray.map states ~f:State.params) ~batch:(fun ~replica:_ ->
              windows)
            |> read
          in
          let ~state, ~loss = update states ~step in
          print_s
            [%message (step : int) (validation : float) ~training:(read loss : float)];
          state
        in
        let states = run initial ~step:1 in
        [%expect {| ((step 1) (validation 2.40842) (training 1.61794)) |}];
        let states = run states ~step:2 in
        [%expect {| ((step 2) (validation 2.40842) (training 2.40842)) |}];
        Iarray.iter states ~f:(fun s -> List.iter (leaves s) ~f:Fox_jit.release))
      ()
  ;;

  let%expect_test "one compiled AdamW update on a fixed window" =
    let ~config, ~seed, ~state, ~windows = fixed_window () in
    let run =
      Fox.jit
        ~result:`Host
        (update ~shard_optimizer:false ~preset:Shakespeare ~config ~bf16:false)
    in
    let ~state, ~loss:before =
      run
        state
        (Batch.create ~dropout:config.dropout ~seed ~step:1 ~replica:0 ~windows)
        (Schedule.create Shakespeare ~step:1)
    in
    let evaluate = Fox.jit ~result:`Host (objective ~config ~bf16:false) in
    let after = evaluate ?key:None (State.params state) windows in
    let rounded x = Float.round_decimal ~decimal_digits:5 (Value.to_float_exn x) in
    let before = rounded before in
    let after = rounded after in
    print_s [%message (before : float) (after : float)];
    [%expect {| ((before 1.12423) (after 1.12408)) |}]
  ;;

  let%expect_test "mixed optimizer on a repeated window across replicas and microbatches" =
    let ~config, ~seed, ~state, ~windows = fixed_window () in
    let muon_lr = 0.025 in
    let initial = init ~muon_lr (State.params state) in
    let elements state =
      leaves state
      |> List.sum (module Int) ~f:(fun x -> Tensor.length (Value.to_tensor_exn x))
    in
    print_s
      [%message
        "state elements" ~adamw:(elements state : int) ~mixed:(elements initial : int)];
    [%expect {| ("state elements" (adamw 2544) (mixed 1776)) |}];
    let run ~replicas ~microbatches =
      let client = Openxla.Client.cpus ~count:replicas in
      let initial = State.upload ~client ~shard_optimizer:false initial in
      let final, losses =
        with_update
          ~muon_lr
          ~preset:(Gpt2_short { steps = 4; warmup_steps = 1; peak = 6e-4 })
          ~client
          ~config
          ~bf16:false
          ~microbatches
          ~seed
          ~batch:(fun ~step:_ ~replica:_ -> windows)
          ~initial
          ~f:(fun ~update ->
            List.fold_map [ 1; 2; 3 ] ~init:initial ~f:(fun state step ->
              let ~state, ~loss = update state ~step in
              let value = Value.to_float_exn loss in
              Fox_jit.release loss;
              state, Float.round_decimal ~decimal_digits:5 value))
          ()
      in
      Iarray.iter final ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release);
      print_s [%message (replicas : int) (microbatches : int) (losses : float list)]
    in
    run ~replicas:1 ~microbatches:1;
    [%expect {| ((replicas 1) (microbatches 1) (losses (1.12423 1.11289 1.09434))) |}];
    run ~replicas:2 ~microbatches:2;
    [%expect {| ((replicas 2) (microbatches 2) (losses (1.12423 1.11289 1.09434))) |}]
  ;;

  let%expect_test "a single device needs exactly one local state" =
    let open Expect_test_helpers_core in
    let client = Openxla.Client.cpu () in
    let ~config, ~seed:_, ~state, ~windows = fixed_window () in
    let evaluate = make_evaluate ~client ~config ~bf16:false ~check_indices:true in
    let batch ~replica:_ =
      print_endline "sample";
      windows
    in
    require_does_raise (fun () -> evaluate [::] ~batch);
    [%expect
      {|
      ("Expected one state per local device"
        (expected 1)
        (received 0))
      |}];
    require_does_raise (fun () ->
      evaluate [: State.params state; State.params state :] ~batch);
    [%expect
      {|
      ("Expected one state per local device"
        (expected 1)
        (received 2))
      |}]
  ;;

  let%expect_test "accumulation can retry after preflight or sampling fails" =
    let open Expect_test_helpers_core in
    let client = Openxla.Client.cpu () in
    let ~config, ~seed, ~state, ~windows = fixed_window () in
    let initial = State.upload ~client ~shard_optimizer:false state in
    let transfers = Fox_jit.Transfers.create () in
    let available = ref 1 in
    let batch ~step ~replica:_ =
      print_s [%message "sample" (step : int)];
      if step > !available then failwith "window unavailable";
      windows
    in
    with_update
      ~preset:Shakespeare
      ~transfers
      ~check_indices:false
      ~client
      ~config
      ~bf16:false
      ~microbatches:2
      ~seed
      ~batch
      ~initial
      ~f:(fun ~update ->
        require_does_raise (fun () -> update [::] ~step:1);
        [%expect
          {|
          ("Expected one state per local device"
            (expected 1)
            (received 0))
          |}];
        require_does_raise (fun () -> update initial ~step:0);
        [%expect {| (Invalid_argument "Fox_optim.corrections: steps start at one") |}];
        require_does_raise (fun () -> update initial ~step:Int.max_value);
        [%expect
          {| (Invalid_argument "nanoGPT: microbatch number exceeds Int.max_value") |}];
        require_does_raise (fun () -> update initial ~step:1);
        [%expect
          {|
          (sample (step 1))
          (sample (step 2))
          (Failure "window unavailable")
          |}];
        (* The retry must count the first window only once. *)
        available := 2;
        let ~state, ~loss = update initial ~step:1 in
        print_s
          [%sexp
            (Float.round_decimal ~decimal_digits:5 (Value.to_float_exn loss) : float)];
        [%expect
          {|
          (sample (step 1))
          (sample (step 2))
          1.12423
        |}];
        (* Both windows share one upload. Each of the three schedule scalars has its own. *)
        print_s
          [%message
            ""
              ~uploads:(Fox_jit.Transfers.uploads transfers : int)
              ~elements:(Fox_jit.Transfers.uploaded_elements transfers : int)
              ~downloads:(Fox_jit.Transfers.downloads transfers : int)];
        [%expect
          {|
          ((uploads   4)
           (elements  13)
           (downloads 1))
          |}];
        Fox_jit.release loss;
        Iarray.iter state ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release))
      ()
  ;;
end

let%expect_test "accumulated updates agree with full batches including both Adam moments" =
  let config : Network.Config.t =
    { context = 4
    ; width = 8
    ; heads = 2
    ; layers = 1
    ; vocabulary = 3
    ; dropout = 0.
    ; fused_attention = false
    ; fused_layer_norm = false
    ; bf16_residual = false
    ; tanh_gelu = false
    ; online_loss = false
    }
  in
  let seed = 1337 in
  let initial = Network.create ~config ~seed |> init in
  let run ~shard_optimizer ~replicas ~microbatches =
    let client = Openxla.Client.cpus ~count:replicas in
    let batch ~batch_size ~step ~replica =
      Tensor.Typed.I64.init_flat ~dims:[: batch_size; 5 :] ~f:(fun i ->
        let j = ((((step - 1) * replicas) + replica) * batch_size * 5) + i in
        I64.of_int ((j + (j / 4)) % 3))
      |> Value.of_typed_tensor
    in
    let initial = State.upload ~client ~shard_optimizer initial in
    let transfers = Fox_jit.Transfers.create () in
    let final, losses =
      with_update
        ~shard_optimizer
        ~preset:Shakespeare
        ~transfers
        ~client
        ~config
        ~bf16:false
        ~microbatches
        ~seed
        ~batch:(batch ~batch_size:(4 / (microbatches * replicas)))
        ~initial
        ~f:(fun ~update ->
          List.fold_map [ 1; 2 ] ~init:initial ~f:(fun state step ->
            let ~state, ~loss = update state ~step in
            let value = Value.to_float_exn loss in
            Fox_jit.release loss;
            state, Float.round_decimal ~decimal_digits:5 value))
        ()
    in
    let uploads = Fox_jit.Transfers.uploaded_elements transfers in
    let downloads = Fox_jit.Transfers.downloaded_elements transfers in
    let evaluate = make_evaluate ~client ~config ~bf16:false ~check_indices:true in
    let loss =
      evaluate
        (Iarray.map final ~f:State.params)
        ~batch:(batch ~batch_size:(4 / replicas) ~step:1)
    in
    let evaluation = Float.round_decimal ~decimal_digits:5 (Value.to_float_exn loss) in
    Fox_jit.release loss;
    print_s
      [%message
        (shard_optimizer : bool)
          (replicas : int)
          (microbatches : int)
          (losses : float list)
          (evaluation : float)
          (uploads : int)
          (downloads : int)];
    let final =
      if shard_optimizer
      then (
        let full =
          State.for_checkpoint ~client ~shard_optimizer final |> Option.value_exn
        in
        Iarray.iter final ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release);
        [: full :])
      else final
    in
    Iarray.map final ~f:(fun state ->
      List.map (leaves state) ~f:(fun value ->
        let tensor = Value.to_tensor_exn value in
        Fox_jit.release value;
        tensor))
  in
  let full = run ~shard_optimizer:false ~replicas:1 ~microbatches:1 in
  [%expect
    {|
    ((shard_optimizer false) (replicas 1) (microbatches 1)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 46) (downloads 2))
    |}];
  let check ~shard_optimizer ~replicas ~microbatches =
    Iarray.iter (run ~shard_optimizer ~replicas ~microbatches) ~f:(fun shard ->
      List.iter2_exn full.:(0) shard ~f:(fun expected actual ->
        if not (Tensor.allclose expected actual)
        then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]))
  in
  check ~shard_optimizer:false ~replicas:1 ~microbatches:2;
  [%expect
    {|
    ((shard_optimizer false) (replicas 1) (microbatches 2)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 46) (downloads 4))
    |}];
  check ~shard_optimizer:false ~replicas:2 ~microbatches:1;
  [%expect
    {|
    ((shard_optimizer false) (replicas 2) (microbatches 1)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 52) (downloads 2))
    |}];
  check ~shard_optimizer:false ~replicas:2 ~microbatches:2;
  [%expect
    {|
    ((shard_optimizer false) (replicas 2) (microbatches 2)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 52) (downloads 4))
    |}];
  check ~shard_optimizer:true ~replicas:1 ~microbatches:1;
  [%expect
    {|
    ((shard_optimizer true) (replicas 1) (microbatches 1)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 46) (downloads 2))
    |}];
  check ~shard_optimizer:true ~replicas:2 ~microbatches:1;
  [%expect
    {|
    ((shard_optimizer true) (replicas 2) (microbatches 1)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 52) (downloads 2))
    |}];
  check ~shard_optimizer:true ~replicas:2 ~microbatches:2;
  [%expect
    {|
    ((shard_optimizer true) (replicas 2) (microbatches 2)
     (losses (1.12095 1.13831)) (evaluation 1.12072) (uploads 52) (downloads 4))
    |}]
;;

let%expect_test "GPT-2 warmup, peak, midpoint and final scheduled rate" =
  let show update =
    let { Schedule.learning_rate; matrix_rate = _; first_moment; second_moment } =
      Schedule.create Gpt2 ~step:update
    in
    let rounded x =
      Float.round_significant ~significant_digits:6 (Value.to_float_exn x)
    in
    print_s
      [%message
        (update : int)
          ~rate:(rounded learning_rate : float)
          ~correct_m:(rounded first_moment : float)
          ~correct_v:(rounded second_moment : float)]
  in
  show 1;
  [%expect {| ((update 1) (rate 2.9985E-07) (correct_m 10) (correct_v 20)) |}];
  show 2000;
  [%expect {| ((update 2000) (rate 0.0005997) (correct_m 1) (correct_v 1)) |}];
  show 2001;
  [%expect {| ((update 2001) (rate 0.0006) (correct_m 1) (correct_v 1)) |}];
  show 301001;
  [%expect {| ((update 301001) (rate 0.00033) (correct_m 1) (correct_v 1)) |}];
  show 600001;
  [%expect {| ((update 600001) (rate 6E-05) (correct_m 1) (correct_v 1)) |}]
;;

let%expect_test "two scans across the warmup boundary match four individual updates" =
  let seed = 1337 in
  let client = Openxla.Client.cpus ~count:2 in
  let compare ~shard_optimizer ~dropout ~bf16 =
    let config : Network.Config.t =
      { context = 4
      ; width = 8
      ; heads = 2
      ; layers = 1
      ; vocabulary = 3
      ; dropout
      ; fused_attention = false
      ; fused_layer_norm = false
      ; bf16_residual = false
      ; tanh_gelu = false
      ; online_loss = false
      }
    in
    let host = Network.create ~config ~seed |> init in
    let upload () = State.upload ~client ~shard_optimizer host in
    let batch ~step ~replica =
      Tensor.Typed.I64.init_flat ~dims:[: 2; 5 :] ~f:(fun i ->
        let j = (((step * 2) + replica) * 10) + i in
        I64.of_int ((j + (j / 4)) % 3))
      |> Value.of_typed_tensor
    in
    let download values =
      let result = Value.to_tensor_exn values in
      Fox_jit.release values;
      result
    in
    let initial = upload () in
    let single, losses =
      with_update
        ~shard_optimizer
        ~preset:Shakespeare
        ~client
        ~config
        ~bf16
        ~microbatches:1
        ~seed
        ~batch
        ~initial
        ~f:(fun ~update ->
          List.fold_map [ 99; 100; 101; 102 ] ~init:initial ~f:(fun state step ->
            let ~state, ~loss = update state ~step in
            state, download loss))
        ()
    in
    let module T = Fox_jit.Transfers in
    let transfers = T.create () in
    let update =
      make_updates
        ~transfers
        ~check_indices:false
        ~shard_optimizer
        ~preset:Shakespeare
        ~client
        ~config
        ~bf16
        ~seed
        ~batch
        ()
    in
    let ~state, ~loss:first = update (upload ()) ~first_step:99 ~count:3 in
    let ~state, ~loss:last = update state ~first_step:102 ~count:1 in
    let observed = Tensor.concat ~dim:0 [ download first; download last ] in
    let expected = Tensor.stack (Iarray.of_list losses) in
    if not (Tensor.allclose expected observed)
    then raise_s [%message (expected : Tensor.t) (observed : Tensor.t)];
    let losses =
      List.init (Tensor.length observed) ~f:(fun i ->
        Tensor.get_exn Float32 observed [: i :]
        |> Float32.to_float
        |> Float.round_decimal ~decimal_digits:5)
    in
    (* Only the windows, three schedule values and any dropout key cross the device
       boundary on input. Read one vector of global losses per call. *)
    print_s
      [%message
        (shard_optimizer : bool)
          (dropout : float)
          (bf16 : bool)
          (losses : float list)
          (T.uploaded_elements transfers : int)
          (T.downloaded_elements transfers : int)
          (T.donations transfers : int)];
    Iarray.iter2_exn single state ~f:(fun single state ->
      List.iter2_exn (leaves single) (leaves state) ~f:(fun expected actual ->
        let expected = download expected in
        let actual = download actual in
        if not (Tensor.allclose expected actual)
        then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]))
  in
  compare ~shard_optimizer:false ~dropout:0.2 ~bf16:false;
  [%expect
    {|
    ((shard_optimizer false) (dropout 0.2) (bf16 false)
     (losses (1.11589 1.137 1.12293 1.1055))
     ("T.uploaded_elements transfers" 112) ("T.downloaded_elements transfers" 4)
     ("T.donations transfers" 108))
    |}];
  compare ~shard_optimizer:true ~dropout:0.2 ~bf16:false;
  [%expect
    {|
    ((shard_optimizer true) (dropout 0.2) (bf16 false)
     (losses (1.11589 1.137 1.12293 1.1055))
     ("T.uploaded_elements transfers" 112) ("T.downloaded_elements transfers" 4)
     ("T.donations transfers" 108))
    |}];
  compare ~shard_optimizer:false ~dropout:0. ~bf16:true;
  [%expect
    {|
    ((shard_optimizer false) (dropout 0) (bf16 true)
     (losses (1.1209 1.1359 1.12079 1.10357))
     ("T.uploaded_elements transfers" 104) ("T.downloaded_elements transfers" 4)
     ("T.donations transfers" 108))
    |}];
  compare ~shard_optimizer:true ~dropout:0. ~bf16:true;
  [%expect
    {|
    ((shard_optimizer true) (dropout 0) (bf16 true)
     (losses (1.1209 1.1359 1.12079 1.10357))
     ("T.uploaded_elements transfers" 104) ("T.downloaded_elements transfers" 4)
     ("T.donations transfers" 108))
    |}]
;;
