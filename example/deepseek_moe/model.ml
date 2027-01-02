open! Core
open! Fox_core
module Moe = Fox_nn.Moe
module Rotary = Fox_nn.Rotary

module Routing = struct
  type t =
    | Tiled of int
    | Ragged

  let of_flags ~cuda ~ragged ~block_size ~default =
    match ragged, cuda, block_size with
    | false, _, _ -> Tiled (Option.value block_size ~default)
    | true, false, _ -> invalid_arg "-ragged requires -cuda"
    | true, true, Some _ -> invalid_arg "-ragged and -block-size are mutually exclusive"
    | true, true, None -> Ragged
  ;;

  let block_size = function
    | Tiled n -> n
    | Ragged -> 1
  ;;
end

module Config = struct
  type t =
    { vocabulary : int
    ; context : int
    ; layers : int
    ; width : int
    ; heads : int
    ; dense_width : int
    ; expert_width : int
    ; shared_experts : int
    ; routed_experts : int
    ; experts_per_token : int
    ; dense_baseline : [ `Active | `Total | `Uniform ] option
    ; init_std : float
    ; fused_attention : bool
    ; checkpoint : [ `Recompute | `Save_products ] option
    }
  [@@deriving sexp_of]

  let deepseek_moe_16b =
    { vocabulary = 102_400
    ; context = 4096
    ; layers = 28
    ; width = 2048
    ; heads = 16
    ; dense_width = 10_944
    ; expert_width = 1408
    ; shared_experts = 2
    ; routed_experts = 64
    ; experts_per_token = 6
    ; dense_baseline = None
    ; init_std = 0.006
    ; fused_attention = false
    ; checkpoint = None
    }
  ;;

  let tiny ~vocabulary =
    { deepseek_moe_16b with
      vocabulary
    ; context = 32
    ; layers = 3
    ; width = 64
    ; heads = 4
    ; dense_width = 352
    ; expert_width = 48
    ; init_std = 0.02
    }
  ;;

  let medium ~vocabulary =
    { deepseek_moe_16b with
      vocabulary
    ; context = 128
    ; layers = 3
    ; width = 512
    ; heads = 4
    ; dense_width = 2736
    ; expert_width = 352
    ; init_std = 0.012
    }
  ;;

  let validate t =
    if t.vocabulary <= 0
       || t.context <= 0
       || t.layers < 2
       || t.width <= 0
       || t.heads <= 0
       || t.width % t.heads <> 0
       || t.width / t.heads % 2 <> 0
       || t.dense_width <= 0
       || t.expert_width <= 0
       || t.shared_experts <= 0
       || t.experts_per_token <= 0
       || t.experts_per_token > t.routed_experts
       || not (Float.is_finite t.init_std && Float.(t.init_std > 0.))
    then raise_s [%message "Invalid DeepSeekMoE configuration" (t : t)]
  ;;

  let baseline_width t =
    match t.dense_baseline with
    | None -> None
    | Some `Uniform -> Some t.dense_width
    | Some ((`Active | `Total) as budget) ->
      let routed =
        match budget with
        | `Active -> t.experts_per_token
        | `Total -> t.routed_experts
      in
      (* A SwiGLU column uses three weights per model feature. Include the router in the
         budget and round to the nearest multiple of 16 columns. *)
      let per_feature =
        (3 * t.expert_width * (t.shared_experts + routed)) + t.routed_experts
      in
      Some (Int.max 1 ((per_feature + 24) / 48) * 16)
  ;;

  let embeddings_norms_and_attention t ~width =
    (2 * t.vocabulary * width)
    + (((2 * t.layers) + 1) * width)
    + (4 * width * width * t.layers)
  ;;

  let parameter_counts t =
    validate t;
    let common =
      embeddings_norms_and_attention t ~width:t.width + (3 * t.width * t.dense_width)
    in
    let count routed =
      let feed_forward =
        match baseline_width t with
        | Some middle -> 3 * t.width * middle
        | None ->
          let router = t.width * t.routed_experts in
          let experts = 3 * t.width * t.expert_width * (t.shared_experts + routed) in
          router + experts
      in
      common + ((t.layers - 1) * feed_forward)
    in
    ~total:(count t.routed_experts), ~active:(count t.experts_per_token)
  ;;

  let wider t =
    let ~total, ~active:_ = parameter_counts t in
    let width = 3 * t.width in
    let heads = 3 * t.heads in
    let fixed = embeddings_norms_and_attention t ~width in
    let unit_cost = 16 * 3 * width * t.layers in
    let groups = (total - fixed + (unit_cost / 2)) / unit_cost in
    if groups < 1 then invalid_arg "Not enough parameters for this model width";
    (* Preserve the initialization variance of projections that consume the wider
       residual. *)
    { t with
      width
    ; heads
    ; dense_width = groups * 16
    ; init_std = t.init_std /. Float.sqrt 3.
    ; dense_baseline = Some `Uniform
    }
  ;;
end

let gain width =
  Tensor.Typed.create Float32 ~dims:[: width :] 1.0s |> Value.of_typed_tensor
;;

type init =
  { normal : dims:int iarray -> Fox_random.t -> Value.t
  ; gain : int -> Value.t
  }

let host (config : Config.t) =
  { normal =
      (fun ~dims key -> Fox_random.normal ~type_:Float32 ~std:config.init_std ~dims key)
  ; gain
  }
;;

let weight init key id ~dims = init.normal ~dims (Fox_random.fold_in key id)

let%fox project
  ~(bf16 : (bool[@static]))
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let linear = Fox_nn.linear ~precision:`Highest () [@fox] in
  match bf16 with
  | false -> linear ~weight x
  | true ->
    linear ~weight:(Value.cast weight Bfloat16) (Value.cast x Bfloat16)
    |> fun y -> Value.cast y Float32
;;

module Attention = struct
  type t =
    { gain : Value.t [@shape [ width ]]
    ; qkv : Value.t [@shape [ width; 3 * width ]]
    ; out : Value.t [@shape [ width; width ]]
    ; ffn_gain : Value.t [@shape [ width ]]
    }
  [@@deriving fox]

  let create ~(init : init) (config : Config.t) key =
    let w = config.width in
    { gain = init.gain w
    ; qkv = weight init key 0 ~dims:[: w; 3 * w :]
    ; out = weight init key 1 ~dims:[: w; w :]
    ; ffn_gain = init.gain w
    }
  ;;

  let%fox forward
    ~(config : (Config.t[@static]))
    ~(bf16 : (bool[@static]))
    ~(positions : Rotary.t)
    ({ gain; qkv; out; ffn_gain } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : residual:(Value.t[@shape [ batch; time; width ]])
      * normalized:(Value.t[@shape [ batch; time; width ]])
    =
    let dims = Value.dims x in
    let width = dims.:(2) in
    let heads = config.heads in
    let shape = [: dims.:(0); dims.:(1); heads; width / heads :] in
    let linear = project ~bf16 [@fox] in
    let norm = Fox_nn.rms_norm () [@fox] in
    let rotate = (Rotary.apply ~layout:`Split_half [@fox]) positions in
    let qkv = norm ~weight:gain x |> linear ~weight:qkv in
    let split i =
      Value.slice qkv ~dim:2 ~start:(i * width) ~stop:((i + 1) * width)
      |> Value.reshape ~dims:shape
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    in
    let query = rotate (split 0) in
    let key = rotate (split 1) in
    let value = split 2 in
    let attended =
      match config.fused_attention with
      | false ->
        (Fox_nn.scaled_dot_product_attention ~precision:`Highest ~causal:true () [@fox])
          ~query
          ~key
          ~value
        |> Value.permute ~axes:[: 0; 2; 1; 3 :]
      | true ->
        if not bf16 then invalid_arg "DeepSeekMoE: fused attention requires BF16";
        (* Apply split-half RoPE in Float32, then pack Q, K and V for cuDNN. *)
        Value.concat [ query; key; value ] ~dim:1
        |> Value.permute ~axes:[: 0; 2; 1; 3 :]
        |> Value.reshape ~dims:[: dims.:(0); dims.:(1); 3; heads; width / heads :]
        |> (fun packed -> Value.cast packed Bfloat16)
        |> (Fox_nn.fused_causal_attention ~dropout:0. [@fox])
    in
    let residual = Value.reshape attended ~dims |> linear ~weight:out |> Value.add x in
    ~residual, ~normalized:(norm ~weight:ffn_gain residual)
  ;;
end

let%fox swiglu
  ~(middle : (int[@static]))
  (x : (Value.t[@shape [ batch; time; 2 * middle ]]))
  : (Value.t[@shape [ batch; time; middle ]])
  =
  let gate = Value.slice x ~dim:2 ~start:0 ~stop:middle in
  let up = Value.slice x ~dim:2 ~start:middle ~stop:(2 * middle) in
  (Fox_nn.swiglu [@fox]) ~gate ~up
;;

module Dense = struct
  type t =
    { down : Value.t [@shape [ middle; width ]]
    ; gate_up : Value.t [@shape [ width; 2 * middle ]]
    }
  [@@deriving fox]

  let create ~init (config : Config.t) key ~middle =
    { gate_up = weight init key 0 ~dims:[: config.width; 2 * middle :]
    ; down = weight init key 1 ~dims:[: middle; config.width :]
    }
  ;;

  let%fox forward
    ~(bf16 : (bool[@static]))
    ({ gate_up; down } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let linear = project ~bf16 [@fox] in
    let middle = (Value.dims down).:(0) in
    linear ~weight:gate_up x |> (swiglu ~middle [@fox]) |> linear ~weight:down
  ;;
end

module Dense_layer = struct
  type t =
    { attention : Attention.t
    ; dense : Dense.t
    }
  [@@deriving fox]

  let create ~init config key ~middle =
    { attention = Attention.create ~init config (Fox_random.fold_in key 0)
    ; dense = Dense.create ~init config (Fox_random.fold_in key 1) ~middle
    }
  ;;

  let%fox forward
    ~(config : (Config.t[@static]))
    ~(bf16 : (bool[@static]))
    ~(positions : Rotary.t)
    ({ attention; dense } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let ~residual, ~normalized =
      (Attention.forward ~config ~bf16 [@fox]) ~positions attention x
    in
    Value.add residual ((Dense.forward ~bf16 [@fox]) dense normalized)
  ;;
end

let%fox project_experts
  ~(routing : (Routing.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(expert_ids : (Value.t[@shape [ blocks ]]))
  ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
  (x : (Value.t[@shape [ blocks; rows; inputs ]]))
  : (Value.t[@shape [ blocks; rows; outputs ]])
  =
  let linear =
    match routing with
    | Tiled _ -> (Moe.linear [@fox]) ~expert_ids
    | Ragged -> (Moe.ragged_linear [@fox]) ~expert_ids
  in
  match bf16 with
  | false -> linear ~weight x
  | true ->
    linear ~weight:(Value.cast weight Bfloat16) (Value.cast x Bfloat16)
    |> fun y -> Value.cast y Float32
;;

let%fox routed
  ~(k : (int[@static]))
  ~(routing : (Routing.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(router : (Value.t[@shape [ width; experts ]]))
  ~(down : (Value.t[@shape [ experts; middle; width ]]))
  ~(gate_up : (Value.t[@shape [ experts; width; 2 * middle ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : output:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])
  =
  let experts = (Value.dims router).:(1) in
  let middle = (Value.dims down).:(1) in
  let ~weights, ~indices, ~balance =
    (project ~bf16:false [@fox]) ~weight:router x |> (Moe.top_k ~k [@fox])
  in
  let block_size = Routing.block_size routing in
  let ~blocks, ~expert_ids, ~order =
    (Moe.dispatch ~experts ~block_size [@fox]) ~indices x
  in
  let linear = (project_experts ~bf16 ~routing [@fox]) ~expert_ids in
  let output =
    linear ~weight:gate_up blocks
    |> (swiglu ~middle [@fox])
    |> linear ~weight:down
    |> (Moe.combine [@fox]) ~weights ~order
  in
  ~output, ~balance
;;

module Sparse = struct
  type t =
    { attention : Attention.t
    ; shared : Dense.t
    ; router : Value.t [@shape [ width; experts ]]
    ; down : Value.t [@shape [ experts; expert_width; width ]]
    ; gate_up : Value.t [@shape [ experts; width; 2 * expert_width ]]
    }
  [@@deriving fox]

  let create_with ~init (config : Config.t) key =
    let w = config.width in
    let e = config.routed_experts in
    let d = config.expert_width in
    { attention = Attention.create ~init config (Fox_random.fold_in key 0)
    ; shared =
        Dense.create
          ~init
          config
          (Fox_random.fold_in key 1)
          ~middle:(config.shared_experts * d)
    ; router = weight init key 2 ~dims:[: w; e :]
    ; gate_up = weight init key 3 ~dims:[: e; w; 2 * d :]
    ; down = weight init key 4 ~dims:[: e; d; w :]
    }
  ;;

  let create config key = create_with ~init:(host config) config key

  let%fox forward
    ~(config : (Config.t[@static]))
    ~(routing : (Routing.t[@static]))
    ~(bf16 : (bool[@static]))
    ~(positions : Rotary.t)
    ({ attention; shared; router; gate_up; down } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : output:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])
    =
    let ~residual, ~normalized =
      (Attention.forward ~config ~bf16 [@fox]) ~positions attention x
    in
    (* Concatenating the two shared SwiGLU hidden axes makes their sum one dense FFN. *)
    let shared = (Dense.forward ~bf16 [@fox]) shared normalized in
    let ~output:routed, ~balance =
      (routed ~k:config.experts_per_token ~routing ~bf16 [@fox])
        ~router
        ~down
        ~gate_up
        normalized
    in
    ~output:(Value.add residual (Value.add shared routed)), ~balance
  ;;
end

module By_layer (Layer : Treeable.S) = struct
  type t = Layer.t iarray

  let tree_of_t blocks =
    Iarray.mapi blocks ~f:(fun i b -> Int.to_string i, Layer.tree_of_t b)
    |> Iarray.to_list
    |> String.Map.of_alist_exn
    |> Value_tree.node
  ;;

  let t_of_tree tree =
    Iarray.init (Value_tree.num_children_exn tree) ~f:(fun i ->
      Value_tree.get_exn tree (Int.to_string i) |> Layer.t_of_tree)
  ;;
end

module Blocks = By_layer (Sparse)
module Dense_layers = By_layer (Dense_layer)

let blocks_spec = Fox.Spec.tree (module Blocks)
let dense_layers_spec = Fox.Spec.tree (module Dense_layers)

type t =
  { tokens : Value.t [@shape [ vocabulary; width ]]
  ; attention : Attention.t
  ; dense : Dense.t
  ; blocks : (Blocks.t[@fox.spec blocks_spec])
  ; dense_layers : (Dense_layers.t[@fox.spec dense_layers_spec])
  ; final_gain : Value.t [@shape [ width ]]
  ; head : Value.t [@shape [ width; vocabulary ]]
  }
[@@deriving fox]

module Training = struct
  module Expert = struct
    type t =
      { down : Value.t [@shape [ experts; depth; width ]]
      ; gate_up : Value.t [@shape [ experts; width; 2 * depth ]]
      }
    [@@deriving fox]
  end

  module Masters = By_layer (Expert)

  type model = t

  let model_spec = fox_spec
  let masters_spec = Fox.Spec.tree (module Masters)

  type t =
    { working : (model[@fox.spec model_spec])
    ; masters : (Masters.t[@fox.spec masters_spec])
    }
  [@@deriving fox]
end

let%fox cast_experts ~(to_ : (Type.Packed.t[@static])) (model : t) : t =
  let (T type_) = to_ in
  let blocks =
    Iarray.map model.blocks ~f:(fun block ->
      { block with
        down = Value.cast block.down type_
      ; gate_up = Value.cast block.gate_up type_
      })
  in
  { model with blocks }
;;

let%fox prepare ~(cache_experts : (bool[@static])) (model : t) : Training.t =
  match cache_experts with
  | false -> { working = model; masters = [::] }
  | true ->
    (* Keep exactly one copy of every Float32 leaf in the state. Only the two routed
       projections also need a reduced precision working copy. *)
    let masters =
      Iarray.map model.blocks ~f:(fun block ->
        Training.Expert.{ down = block.down; gate_up = block.gate_up })
    in
    { working = (cast_experts ~to_:(T Bfloat16) [@fox]) model; masters }
;;

let%fox working (state : Training.t) : t = state.working

let%fox masters ({ working; masters } : Training.t) : t =
  match Iarray.length masters with
  | 0 -> working
  | _ ->
    let blocks =
      Iarray.map2_exn working.blocks masters ~f:(fun block { down; gate_up } ->
        { block with down; gate_up })
    in
    { working with blocks }
;;

let create_with ~init ~config ~seed =
  Config.validate config;
  let key = Fox_random.key seed in
  let key i = Fox_random.fold_in key i in
  let w = config.width in
  let layers create =
    Iarray.init (config.layers - 1) ~f:(fun i -> create (key (i + 4)))
  in
  let ~blocks, ~dense_layers =
    match Config.baseline_width config with
    | None -> ~blocks:(layers (Sparse.create_with ~init config)), ~dense_layers:[::]
    | Some middle ->
      ~blocks:[::], ~dense_layers:(layers (Dense_layer.create ~init config ~middle))
  in
  { tokens = weight init (key 0) 0 ~dims:[: config.vocabulary; w :]
  ; attention = Attention.create ~init config (key 1)
  ; dense = Dense.create ~init config (key 2) ~middle:config.dense_width
  ; blocks
  ; dense_layers
  ; final_gain = init.gain w
  ; head = weight init (key 3) 0 ~dims:[: w; config.vocabulary :]
  }
;;

let create ~config ~seed = create_with ~init:(host config) ~config ~seed

let create_on_device ~client ~(config : Config.t) ~seed =
  let module Dims = struct
    type t = int iarray [@@deriving compare, hash, sexp_of]
  end
  in
  let samplers = Hashtbl.create (module Dims) in
  let allocated = ref [] in
  let keep x =
    allocated := x :: !allocated;
    x
  in
  let normal ~dims key =
    let draw =
      Hashtbl.find_or_add samplers dims ~default:(fun () ->
        Fox.jit ~client (Fox_random.normal_from_key ~std:config.init_std ~dims))
    in
    draw (Fox_random.device_key key) |> keep
  in
  let gain width = Fox_jit.device_put ~client (gain width) |> keep in
  try
    let model = create_with ~init:{ normal; gain } ~config ~seed in
    List.iter !allocated ~f:Fox_jit.block_until_ready;
    model
  with
  | exn ->
    List.iter !allocated ~f:Fox_jit.release;
    raise exn
;;

let%fox split ~(time : (int[@static])) (windows : (Value.t[@shape [ batch; time + 1 ]]))
  : ids:(Value.t[@shape [ batch; time ]]) * targets:(Value.t[@shape [ batch; time ]])
  =
  let ids = Value.slice windows ~dim:1 ~start:0 ~stop:time in
  let targets = Value.slice windows ~dim:1 ~start:1 ~stop:(time + 1) in
  ~ids, ~targets
;;

let%fox forward
  ~(config : (Config.t[@static]))
  ~(routing : (Routing.t[@static]))
  ~(bf16 : (bool[@static]))
  ({ tokens; attention; dense; blocks; dense_layers; final_gain; head } : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : logits:(Value.t[@shape [ batch; time; vocabulary ]]) * balance:(Value.t[@shape []])
  =
  Config.validate config;
  let dims = Value.dims ids in
  let time = dims.:(1) in
  if dims.:(0) = 0 || time = 0 || time > config.context
  then invalid_arg "DeepSeekMoE: expected nonempty sequences within the context length";
  let matches =
    match Config.baseline_width config with
    | None -> Iarray.is_empty dense_layers && Iarray.length blocks = config.layers - 1
    | Some middle ->
      Iarray.is_empty blocks
      && Iarray.length dense_layers = config.layers - 1
      && Iarray.for_all dense_layers ~f:(fun layer ->
        (Value.dims layer.dense.down).:(0) = middle)
  in
  if (not matches)
     || (not
           (Iarray.equal
              Int.equal
              (Value.dims tokens)
              [: config.vocabulary; config.width :]))
     || (Value.dims dense.down).:(0) <> config.dense_width
     || Iarray.exists blocks ~f:(fun block ->
       (Value.dims block.router).:(1) <> config.routed_experts
       || (Value.dims block.down).:(1) <> config.expert_width
       || (Value.dims block.shared.down).:(0)
          <> config.shared_experts * config.expert_width)
  then invalid_arg "DeepSeekMoE: configuration and parameter shapes disagree";
  let positions = Rotary.create ~time ~depth:(config.width / config.heads) () in
  let x = (Fox_nn.embedding [@fox]) ~weight:tokens ids in
  let layer = Dense_layer.forward ~config ~bf16 in
  let first = (layer [@fox]) ~positions { attention; dense } x in
  let layer =
    match config.checkpoint with
    | Some policy -> Fox.remat ~policy layer
    | None -> layer
  in
  let output =
    Iarray.fold dense_layers ~init:first ~f:(fun x params ->
      (layer [@fox]) ~positions params x)
  in
  let block = Sparse.forward ~config ~routing ~bf16 in
  let block =
    match config.checkpoint with
    | Some policy -> Fox.remat ~policy block
    | None -> block
  in
  let block = (block [@fox]) ~positions in
  let ~output, ~balance =
    Iarray.fold
      blocks
      ~init:(~output, ~balance:(Value.scalar_like x 0.))
      ~f:(fun (~output, ~balance) params ->
        let ~output, ~balance:aux = block params output in
        ~output, ~balance:(Value.add balance aux))
  in
  let logits =
    (Fox_nn.rms_norm () [@fox]) ~weight:final_gain output
    |> (project ~bf16 [@fox]) ~weight:head
  in
  ~logits, ~balance
;;

let%fox evaluate
  ~(config : (Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(routing : (Routing.t[@static]))
  (params : t)
  (windows : (Value.t[@shape [ batch; columns ]]))
  : cross_entropy:(Value.t[@shape []]) * balance:(Value.t[@shape []])
  =
  let ~ids, ~targets = (split ~time:config.context [@fox]) windows in
  let ~logits, ~balance = (forward ~config ~routing ~bf16 [@fox]) params ids in
  let cross_entropy = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
  ~cross_entropy, ~balance:(Value.scale balance (1. /. Float.of_int (config.layers - 1)))
;;

let%fox loss
  ~(config : (Config.t[@static]))
  ~(routing : (Routing.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  (model : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape []])
  =
  let ~logits, ~balance = (forward ~config ~routing ~bf16 [@fox]) model ids in
  let language = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
  Value.add language (Value.scale balance 0.001)
;;

module Optim = Fox_optim.Make (struct
    type nonrec t = t

    let tree_of_t = tree_of_t
    let t_of_tree = t_of_tree
  end)

let%fox train_step
  ~(config : (Config.t[@static]))
  ~(learning_rate : (float[@static]))
  ~(routing : (Routing.t[@static]))
  (state : Training.t)
  (windows : (Value.t[@shape [ batch; columns ]]))
  : state:Training.t * loss:(Value.t[@shape []])
  =
  let cache_experts = not (Iarray.is_empty state.masters) in
  let ~ids, ~targets = (split ~time:config.context [@fox]) windows in
  let%fox objective (model : t) : (Value.t[@shape []]) =
    (loss ~config ~routing ~bf16:true [@fox]) ~targets model ids
  in
  let working = state.working in
  let ~gradient, ~value:loss = (Fox.grad_and_value objective [@fox]) working in
  let gradient =
    match cache_experts with
    | false -> gradient
    | true -> (cast_experts ~to_:(T Float32) [@fox]) gradient
  in
  let gradients = (Optim.clip_by_global_norm ~max_norm:1. [@fox]) gradient in
  let learning_rate = Value.of_float ~type_:Float32 learning_rate in
  let params = (Optim.sgd [@fox]) ~learning_rate ~gradients ((masters [@fox]) state) in
  let state = (prepare ~cache_experts [@fox]) params in
  ~state, ~loss
;;

let%expect_test "trace gradients at all 28 layers without allocating the matrices" =
  let config = { Config.deepseek_moe_16b with fused_attention = true } in
  let type_id = Type_equal.Id.create ~name:"weight shape" [%sexp_of: unit] in
  let normal ~dims _ =
    Value.create ~type_id ~value:() ~shape:{ Shape.dims; type_ = T Float32 }
  in
  let in_tree_def =
    create_with ~init:{ normal; gain } ~config ~seed:0 |> tree_of_t |> Value_tree.to_def
  in
  let tokens =
    Tensor.Typed.create Int64 ~dims:[: 1; config.context + 1 :] 0L
    |> Value.of_typed_tensor
  in
  let show policy =
    let config = { config with checkpoint = Some policy } in
    let%fox objective (params : t) : (Value.t[@shape []]) =
      let ~ids, ~targets = (split ~time:config.context [@fox]) tokens in
      (loss ~config ~routing:Ragged ~bf16:true [@fox]) ~targets params ids
    in
    let expr = Fox.Fn.trace ~in_tree_def (Fox.grad objective) in
    let gradients = Value_tree.Def.flatten expr.out_tree_def in
    let elements =
      List.sum (module Int) gradients ~f:(fun shape ->
        Iarray.fold shape.Shape.dims ~init:1 ~f:( * ))
    in
    let expert_projections =
      List.count expr.equations ~f:(fun eq ->
        match eq.op with
        | Ragged_dot { lhs = _; rhs = _; ids = _; groups = _; mode = `Matmul } -> true
        | _ -> false)
    in
    let gradients = List.length gradients in
    (* Saving attention splits each block's replay into two runs. *)
    let replays = Map.length (Expr.replay_inputs expr) in
    print_s
      [%message
        (gradients : int) (elements : int) (replays : int) (expert_projections : int)]
  in
  show `Recompute;
  [%expect
    {|
    ((gradients 252) (elements 16375728128) (replays 27)
     (expert_projections 108))
    |}];
  show `Save_products;
  [%expect
    {| ((gradients 252) (elements 16375728128) (replays 54) (expert_projections 54)) |}]
;;
