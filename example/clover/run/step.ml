open! Core
open! Ox
open! Fox_core

module Adam =
  Fox_optim.Make_with_betas
    (Clover_model)
    (struct
      let beta1 = 0.9
      let beta2 = 0.95
    end)

module State = Adam.State

let initial ~(recipe : Recipe.t) ~seed ~scan =
  let params = Clover_model.create ~config:recipe.config ~seed in
  Adam.init (if scan then Clover_model.stack params else params)
;;

(* Moments may be flat shards, while parameters and gradients share their full shapes. *)
let state_spec_of_params params =
  Fox.Spec.tree ~schema:(Node [ "params", Fox.Spec.schema params ]) (module State)
;;

let state_spec = state_spec_of_params Clover_model.fox_spec

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; key : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ~seed ~replica ~step ~index windows =
    let key = Fox_random.fold_in (Fox_random.key seed) step in
    let key = Fox_random.fold_in key replica in
    let key = Fox_random.fold_in key index |> Fox_random.device_key in
    { windows; key }
  ;;
end

module Schedule = struct
  type t =
    { learning_rate : Value.t [@shape []]
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]

  let create recipe ~step =
    let learning_rate =
      Value.of_float ~type_:Float32 (Recipe.learning_rate recipe ~step)
    in
    let ~first_moment, ~second_moment = Adam.corrections ~type_:Float32 ~step () in
    { learning_rate; first_moment; second_moment }
  ;;
end

module Accumulator = struct
  type t =
    { state : (State.t[@fox.spec state_spec])
    ; gradients : Clover_model.t
    ; loss : Value.t [@shape []]
    }
  [@@deriving fox]

  let leaves t = tree_of_t t |> Value_tree.flatten

  let%fox reset (state : (State.t[@fox.spec state_spec])) : t =
    let zero = Value.of_float ~type_:Float32 0. in
    let gradients =
      Clover_model.tree_of_t (State.params state)
      |> Value_tree.map ~f:(fun p -> Value.broadcast zero ~dims:(Value.dims p))
      |> Clover_model.t_of_tree
    in
    { state; gradients; loss = zero }
  ;;

  let%fox add ~(carry : t) ~(loss : (Value.t[@shape []])) (gradient : Clover_model.t) : t =
    let tree = Clover_model.tree_of_t gradient in
    let gradients =
      List.map2_exn
        (Value_tree.flatten (Clover_model.tree_of_t carry.gradients))
        (Value_tree.flatten tree)
        ~f:Value.add
      |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
      |> Clover_model.t_of_tree
    in
    { carry with gradients; loss = Value.add carry.loss loss }
  ;;
end

let%fox objective
  ~(config : (Clover_model.Config.t[@static]))
  ~(execution : (Clover_model.Execution.t[@static]))
  ~(online_loss : (bool[@static]))
  (params : Clover_model.t)
  ({ windows; key } : Batch.t)
  : (Value.t[@shape []])
  =
  let ~ids, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
  let logits = (Clover_model.forward ~config ~execution [@fox]) ~key params ids in
  match online_loss with
  | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
  | true ->
    (Fox_loss.Sparse.online_cross_entropy () [@fox]) ~targets (Value.cast logits Bfloat16)
;;

let%fox accumulate
  ~(config : (Clover_model.Config.t[@static]))
  ~(execution : (Clover_model.Execution.t[@static]))
  ~(online_loss : (bool[@static]))
  ~(microbatches : (int[@static]))
  ~(carry : Accumulator.t)
  ~(input : Batch.t)
  : carry:Accumulator.t * output:unit
  =
  let%fox loss (params : Clover_model.t) : (Value.t[@shape []]) =
    let loss = (objective ~config ~execution ~online_loss [@fox]) params input in
    Value.scale loss (1. /. Float.of_int microbatches)
  in
  let params = State.params carry.state in
  let ~value:loss, ~gradient = (Fox.grad_and_value loss [@fox]) params in
  let carry = (Accumulator.add [@fox]) ~carry ~loss gradient in
  ~carry, ~output:()
;;

let%fox apply
  ~(shard_optimizer : (bool[@static]))
  ({ state; gradients; loss } : Accumulator.t)
  ({ learning_rate; first_moment; second_moment } : Schedule.t)
  : next:Accumulator.t * loss:(Value.t[@shape []])
  =
  let loss = Fox.Parallel.pmean loss in
  let corrections = ~first_moment, ~second_moment in
  let update ~gradients fn = (fn [@fox]) ~learning_rate ~corrections ~gradients state in
  let state =
    match shard_optimizer with
    | true ->
      (* Sharded Adam averages the gradients in its reduce-scatter. *)
      update ~gradients (Adam.Sharded.adamw ~eps:1e-6 ~weight_decay:0. ())
    | false ->
      let gradients =
        Clover_model.tree_of_t gradients
        |> Value_tree.map ~f:Fox.Parallel.pmean
        |> Clover_model.t_of_tree
      in
      update ~gradients (Adam.adamw ~eps:1e-6 ~weight_decay:0. ())
  in
  ~next:((Accumulator.reset [@fox]) state), ~loss
;;

let%fox evaluate
  ~(config : (Clover_model.Config.t[@static]))
  ~(execution : (Clover_model.Execution.t[@static]))
  ~(online_loss : (bool[@static]))
  (params : Clover_model.t)
  (batch : Batch.t)
  : (Value.t[@shape []])
  =
  (objective ~config ~execution ~online_loss [@fox]) params batch |> Fox.Parallel.pmean
;;

type t =
  { train_step : unit -> float
  ; validation_loss : unit -> float
  ; save : path:string -> unit
  }

let read_loss x =
  let loss = Value.to_float_exn x in
  if not (Float.is_finite loss)
  then raise_s [%message "Non-finite CloverLM loss" (loss : float)];
  loss
;;

let upload ~client ~shard_optimizer state =
  let replicas = Openxla.Client.device_count client in
  let leaves state = State.tree_of_t state |> Value_tree.flatten in
  let reset = Fox.pmap ~client ~donate:leaves Accumulator.reset in
  let uploaded =
    match shard_optimizer with
    | true ->
      Fox_jit.device_put_sharded (module State) ~client (fun ~replica ->
        Adam.Sharded.of_state state ~replica ~replicas)
    | false -> Fox_jit.device_put_replicated (module State) ~client state
  in
  Exn.protect
    ~f:(fun () -> reset uploaded)
    ~finally:(fun () ->
      Iarray.iter uploaded ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release))
;;

type initialization =
  | Host of State.t
  | On_device of { scan : bool }

let fresh_spec = Fox.Spec.tree (module Accumulator)

(* Only a scalar key is available to bind dimensions during initialization. *)
let fresh_state_spec ~config ~scan =
  let params = Fox.Fn.output (Clover_model.create_from_key ~config ~scan) in
  state_spec_of_params params
;;

let%fox create_state
  ~(scan : (bool[@static]))
  ~(config : (Clover_model.Config.t[@static]))
  ~(shard_optimizer : (bool[@static]))
  (key : (Value.t[@shape []]))
  : (State.t[@fox.spec fresh_state_spec ~config ~scan])
  =
  let params = (Clover_model.create_from_key ~config ~scan [@fox]) key in
  match shard_optimizer with
  | true -> (Adam.Sharded.init_on_device [@fox]) params
  | false -> (Adam.init_on_device [@fox]) params
;;

let%fox create_accumulator
  ~(scan : (bool[@static]))
  ~(config : (Clover_model.Config.t[@static]))
  ~(shard_optimizer : (bool[@static]))
  (key : (Value.t[@shape []]))
  : (Accumulator.t[@fox.spec fresh_spec])
  =
  let state = (create_state ~scan ~config ~shard_optimizer [@fox]) key in
  (Accumulator.reset [@fox]) state
;;

let checkpoint_def ~(recipe : Recipe.t) ~scan =
  (* Checkpoints gather both moments, even when training with sharded Adam. *)
  let init = create_state ~scan ~config:recipe.config ~shard_optimizer:false in
  let in_tree_def = Value_tree.Def.leaf_of_shape { dims = [::]; type_ = T Int64 } in
  (Fox.Fn.trace init ~in_tree_def).out_tree_def
;;

let load_exn ~recipe ~scan ~path =
  let def = checkpoint_def ~recipe ~scan in
  Fox_checkpoint.load_from_def (module State) ~path ~def |> Or_error.ok_exn
;;

let%expect_test "derive the full reference checkpoint layout without allocating weights" =
  let recipe = Recipe.create Reference in
  let show ~scan =
    let def = checkpoint_def ~recipe ~scan in
    let leaves = Value_tree.Def.length def in
    let elements =
      List.sum (module Int) (Value_tree.Def.flatten def) ~f:(fun shape ->
        Iarray.fold shape.Shape.dims ~init:1 ~f:( * ))
    in
    print_s [%message (leaves : int) (elements : int)]
  in
  show ~scan:false;
  [%expect {| ((leaves 789) (elements 12078659460)) |}];
  show ~scan:true;
  [%expect {| ((leaves 33) (elements 12078659460)) |}]
;;

let sampler data ~(recipe : Recipe.t) ~split ~replica ~skip =
  Climbmix.sampler data ~split ~context:recipe.config.context ~replica ~seed:654356 ~skip
;;

let validation_batches ~(recipe : Recipe.t) ~data ~seed ~replica_ids ~microbatches =
  let batch_size = recipe.micro_batch_size in
  (* Each replica owns a consecutive slice of one stream, even across workers. *)
  let draws =
    Iarray.map replica_ids ~f:(fun replica ->
      let skip = replica * microbatches * batch_size in
      sampler data ~recipe ~split:`Validation ~replica:0 ~skip)
  in
  Iarray.init microbatches ~f:(fun index ->
    Iarray.map2_exn replica_ids draws ~f:(fun replica draw ->
      Batch.create ~seed ~replica ~step:0 ~index (draw ~batch_size)))
;;

let%expect_test "first validation token by round and local replica on each worker" =
  let recipe = Recipe.create ~micro_batch_size:1 Tiny in
  let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
  let show ~microbatches replica_ids =
    validation_batches ~recipe ~data ~seed:42 ~replica_ids ~microbatches
    |> Iarray.map ~f:(fun round ->
      Iarray.map round ~f:(fun (batch : Batch.t) ->
        Tensor.Typed.get (Value.to_typed_tensor_exn Int64 batch.windows) [: 0; 0 :]))
    |> [%sexp_of: int64 iarray iarray]
    |> print_s
  in
  show ~microbatches:8 [: 0 :];
  [%expect {| ((0) (30) (20) (5) (29) (25) (30) (0)) |}];
  show ~microbatches:2 [: 0; 1 :];
  [%expect {| ((0 20) (30 5)) |}];
  show ~microbatches:2 [: 2; 3 :];
  [%expect {| ((29 30) (25 0)) |}]
;;

let with_trainer
  ~client
  ~(recipe : Recipe.t)
  ~execution
  ~shard_optimizer
  ~online_loss
  ~data
  ~seed
  ~start
  initialization
  ~f
  =
  let config = recipe.config in
  if Climbmix.vocabulary data <> config.vocabulary
  then invalid_arg "CloverLM: data and model vocabularies differ";
  if start < 0 || start > recipe.updates then invalid_arg "CloverLM: invalid resume step";
  let replicas = Openxla.Client.device_count client in
  let local = Openxla.Client.local_device_count client in
  let microbatches = Recipe.accumulation recipe ~replicas in
  let batch_size = recipe.micro_batch_size in
  let first_replica = Openxla.Client.process_index client * local in
  let replica_ids = Iarray.init local ~f:(fun device -> first_replica + device) in
  let skip = start * (recipe.batch_size / replicas) in
  let samples =
    Iarray.map replica_ids ~f:(fun replica ->
      sampler data ~recipe ~split:`Train ~replica ~skip)
  in
  let fixed = validation_batches ~recipe ~data ~seed ~replica_ids ~microbatches in
  (* The sampler has checked every ID, including the final target of each window. *)
  let scan =
    Fox.pmap_scan
      ~client
      ~check_indices:false
      ~donate:Accumulator.leaves
      (accumulate ~config ~execution ~online_loss ~microbatches)
  in
  let finish =
    Fox.pmap ~client ~donate:(fun (x, _) -> Accumulator.leaves x) (apply ~shard_optimizer)
  in
  let evaluate =
    Fox.pmap
      ~client
      ~result:`Host
      ~check_indices:false
      (evaluate ~config ~execution ~online_loss)
  in
  let gather =
    match shard_optimizer with
    | true -> Adam.Sharded.gather ~client
    | false ->
      fun states ->
        if Openxla.Client.process_index client = 0 then Some states.:(0) else None
  in
  let completed = ref start in
  let states =
    match initialization with
    | Host state -> upload ~client ~shard_optimizer state
    | On_device { scan } ->
      if start <> 0 then invalid_arg "Fresh CloverLM weights require step zero";
      (* Training draws are keyed by the one-based step. Replicas must start with
         identical weights even though their data and quantization keys differ. *)
      let key = Fox_random.fold_in (Fox_random.key seed) 0 |> Fox_random.device_key in
      let initialize =
        Fox.pmap ~client (create_accumulator ~config ~scan ~shard_optimizer)
      in
      initialize (Iarray.init local ~f:(fun _ -> key))
  in
  let states = ref states in
  let train_step () =
    let step = !completed + 1 in
    let schedule = Schedule.create recipe ~step in
    let inputs =
      Iarray.mapi !states ~f:(fun device init ->
        let inputs =
          Iarray.init microbatches ~f:(fun index ->
            let windows = samples.:(device) ~batch_size in
            Batch.create ~seed ~replica:replica_ids.:(device) ~step ~index windows)
          |> Fox.stack_host (module Batch)
        in
        ~init, ~inputs)
    in
    states := scan inputs |> Iarray.map ~f:(fun (~carry, ~outputs:()) -> carry);
    let outputs = finish (Iarray.map !states ~f:(fun x -> x, schedule)) in
    states := Iarray.map outputs ~f:(fun (~next, ~loss:_) -> next);
    completed := step;
    Exn.protect
      ~f:(fun () ->
        let ~next:_, ~loss = outputs.:(0) in
        read_loss loss)
      ~finally:(fun () ->
        Iarray.iter outputs ~f:(fun (~next:_, ~loss) -> Fox_jit.release loss))
  in
  let validation_loss () =
    (* Each round already averages the same number of targets over all replicas. *)
    let total =
      Iarray.fold fixed ~init:0. ~f:(fun total batches ->
        let inputs =
          Iarray.map2_exn !states batches ~f:(fun x batch -> State.params x.state, batch)
        in
        total +. read_loss (evaluate inputs).:(0))
    in
    total /. Float.of_int microbatches
  in
  let save ~path =
    let states = Iarray.map !states ~f:(fun x -> x.state) in
    Option.iter
      (gather states)
      ~f:(Fox_checkpoint.save (module State) ~path ~step:!completed ~seed)
  in
  Exn.protect
    ~f:(fun () -> f { train_step; validation_loss; save })
    ~finally:(fun () ->
      Iarray.iter !states ~f:(fun x ->
        List.iter (Accumulator.leaves x) ~f:Fox_jit.release))
;;
