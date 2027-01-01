open! Core
open! Ox
open! Fox_core

module Config = struct
  type t =
    { context : int
    ; vocabulary : int
    ; layers : int
    ; heads : int
    ; kv_heads : int
    ; depth : int
    }
  [@@deriving sexp_of]

  let tiny =
    { context = 16; vocabulary = 64; layers = 2; heads = 4; kv_heads = 1; depth = 8 }
  ;;

  let probe =
    { context = 128
    ; vocabulary = 32_000
    ; layers = 1
    ; heads = 4
    ; kv_heads = 1
    ; depth = 128
    }
  ;;

  let reference =
    { context = 1024
    ; vocabulary = 32_000
    ; layers = 29
    ; heads = 28
    ; kv_heads = 7
    ; depth = 128
    }
  ;;

  let scaled = { reference with heads = 4; kv_heads = 1 }
  let width t = t.heads * t.depth
  let kv_width t = t.kv_heads * t.depth

  let validate ({ context; vocabulary; layers; heads; kv_heads; depth } as config) =
    if context <= 0
       || vocabulary <= 0
       || layers <= 0
       || heads <= 0
       || kv_heads <= 0
       || heads % kv_heads <> 0
       || depth <= 0
       || depth % 2 <> 0
    then raise_s [%message "Invalid CloverLM configuration" (config : t)]
  ;;

  let parameters t =
    validate t;
    let width = width t in
    let attention = (2 * width * (width + kv_width t)) + t.heads in
    let mlp = 8 * width * width in
    (t.vocabulary * width) + (t.layers * (attention + mlp + (2 * width))) + width
  ;;
end

module type Projection = sig
  val%fox linear
    :  key:(Value.t[@shape []])
    -> weight:(Value.t[@shape [ output; input ]])
    -> (Value.t[@shape [ tokens; input ]])
    -> (Value.t[@shape [ tokens; output ]])
end

module Precision = struct
  type t =
    | Float32
    | Bfloat16
    | Custom of (module Projection)

  let%fox cast ~(precision : (t[@static])) (x : (Value.t[@shape dims]))
    : (Value.t[@shape dims])
    =
    match precision with
    | Float32 -> x
    | Bfloat16 | Custom _ -> Value.cast x Bfloat16
  ;;
end

module Execution = struct
  type t =
    { precision : Precision.t
    ; fused_attention : bool
    ; checkpoint : bool
    }

  let float32 = { precision = Float32; fused_attention = false; checkpoint = false }
end

let%fox linear
  ~(precision : (Precision.t[@static]))
  ~(key : (Value.t[@shape []]))
  ~(weight : (Value.t[@shape [ output; input ]]))
  (x : (Value.t[@shape [ batch; time; input ]]))
  : (Value.t[@shape [ batch; time; output ]])
  =
  let batch = (Value.dims x).:(0) in
  let time = (Value.dims x).:(1) in
  let output = (Value.dims weight).:(0) in
  let x = Value.reshape x ~dims:[: batch * time; (Value.dims x).:(2) :] in
  let x = (Precision.cast ~precision [@fox]) x in
  let weight = (Precision.cast ~precision [@fox]) weight in
  let y =
    match precision with
    | Float32 | Bfloat16 -> Value.matmul ~precision:`Highest x (Value.transpose weight)
    | Custom (module P) -> (P.linear [@fox]) ~key ~weight x
  in
  Value.reshape y ~dims:[: batch; time; output :]
;;

let%fox rms_norm
  ~(precision : (Precision.t[@static]))
  ~(gain : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  (* torch.nn.RMSNorm uses the epsilon of the accumulation type. *)
  (Fox_nn.rms_norm ~eps:0x1p-23 () [@fox]) ~weight:gain (Value.cast x Float32)
  |> (Precision.cast ~precision [@fox])
  |> fun y -> Value.cast y Float32
;;

let%fox unit_norm (x : (Value.t[@shape [ batch; heads; time; depth ]]))
  : (Value.t[@shape [ batch; heads; time; depth ]])
  =
  let x = Value.cast x Float32 in
  let sum = Value.sum (Value.mul x x) ~dims:(`Just [ 3 ]) ~keep_dims:true in
  (* Clamp before sqrt so the derivative at an all-zero vector is finite. *)
  let floor = Value.broadcast (Value.scalar_like x 1e-24) ~dims:(Value.dims sum) in
  let norm = Value.sqrt (Value.maximum sum floor) in
  Value.div x (Value.broadcast norm ~dims:(Value.dims x))
;;

let%fox repeat_heads
  ~(heads : (int[@static]))
  (x : (Value.t[@shape [ batch; groups; time; depth ]]))
  : (Value.t[@shape [ batch; heads; time; depth ]])
  =
  let dims = Value.dims x in
  let batch = dims.:(0) in
  let groups = dims.:(1) in
  let time = dims.:(2) in
  let depth = dims.:(3) in
  Value.reshape x ~dims:[: batch; groups; 1; time; depth :]
  |> Value.broadcast ~dims:[: batch; groups; heads / groups; time; depth :]
  |> Value.reshape ~dims:[: batch; heads; time; depth :]
;;

let%fox attention
  ~(execution : (Execution.t[@static]))
  ~(scale : (Value.t[@shape [ 1; heads; 1; 1 ]]))
  ~(query : (Value.t[@shape [ batch; heads; time; depth ]]))
  ~(key : (Value.t[@shape [ batch; groups; time; depth ]]))
  ~(value : (Value.t[@shape [ batch; groups; time; depth ]]))
  : (Value.t[@shape [ batch; time; heads; depth ]])
  =
  let dims = Value.dims query in
  let batch = dims.:(0) in
  let heads = dims.:(1) in
  let time = dims.:(2) in
  let depth = dims.:(3) in
  let repeat = repeat_heads ~heads [@fox] in
  let query = (unit_norm [@fox]) query in
  let key = (unit_norm [@fox]) key |> repeat in
  let value = repeat value in
  match execution.fused_attention with
  | true ->
    (* cuDNN divides scores by sqrt(depth). CloverLM's learned scale replaces it. *)
    let query =
      Value.mul query (Value.broadcast scale ~dims)
      |> fun q -> Value.scale q (Float.sqrt (Float.of_int depth))
    in
    let pack x =
      Value.cast x Bfloat16
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
      |> Value.reshape ~dims:[: batch; time; 1; heads; depth :]
    in
    Value.concat [ pack query; pack key; pack value ] ~dim:2
    |> (Fox_nn.fused_causal_attention ~dropout:0. [@fox])
  | false ->
    let cast = Precision.cast ~precision:execution.precision [@fox] in
    let scores =
      Value.matmul ~precision:`Highest (cast query) (Value.transpose (cast key))
      |> fun x -> Value.cast x Float32
    in
    let dims = Value.dims scores in
    let scores = Value.mul scores (Value.broadcast scale ~dims) in
    let mask_dims = [: time; time :] in
    let columns =
      Value.indices (Iarray.init time ~f:Fn.id) |> Value.broadcast ~dims:mask_dims
    in
    let limits =
      Value.indices (Iarray.init time ~f:Int.succ)
      |> Value.reshape ~dims:[: time; 1 :]
      |> Value.broadcast ~dims:mask_dims
    in
    let mask = Value.lt columns limits |> Value.broadcast ~dims in
    let on_false = Value.broadcast (Value.scalar_like scores Float.neg_infinity) ~dims in
    let weights =
      Value.select ~mask ~on_true:scores ~on_false |> Value.softmax ~dim:3 |> cast
    in
    Value.matmul ~precision:`Highest weights value |> Value.permute ~axes:[: 0; 2; 1; 3 :]
;;

let gain width =
  Tensor.Typed.create Float32 ~dims:[: width :] 1.0s |> Value.of_typed_tensor
;;

let matrix key ~input ~output =
  Fox_random.normal ~type_:Float32 ~std:0.02 ~dims:[: output; input :] key
;;

module Block = struct
  type t =
    { query : Value.t [@shape [ width; width ]]
    ; key : Value.t [@shape [ kv_width; width ]]
    ; value : Value.t [@shape [ kv_width; width ]]
    ; project : Value.t [@shape [ width; width ]]
    ; scale : Value.t [@shape [ 1; heads; 1; 1 ]]
    ; attention_gain : Value.t [@shape [ width ]]
    ; up : Value.t [@shape [ 4 * width; width ]]
    ; down : Value.t [@shape [ width; 4 * width ]]
    ; mlp_gain : Value.t [@shape [ width ]]
    }
  [@@deriving fox]

  let create config ~weight =
    let width = Config.width config in
    let kv_width = Config.kv_width config in
    let scale =
      Tensor.Typed.create
        Float32
        ~dims:[: 1; config.heads; 1; 1 :]
        (Float32.of_float (Float.sqrt (Float.of_int config.depth)))
      |> Value.of_typed_tensor
    in
    { query = weight 0 ~input:width ~output:width
    ; key = weight 1 ~input:width ~output:kv_width
    ; value = weight 2 ~input:width ~output:kv_width
    ; project = weight 3 ~input:width ~output:width
    ; scale
    ; attention_gain = gain width
    ; up = weight 4 ~input:width ~output:(4 * width)
    ; down = weight 5 ~input:(4 * width) ~output:width
    ; mlp_gain = gain width
    }
  ;;

  let%fox forward
    ~(config : (Config.t[@static]))
    ~(execution : (Execution.t[@static]))
    ~(rope : (Fox_nn.Rotary.t[@static]))
    ~(keys : (Value.t[@shape [ 6 ]]))
    ({ query; key; value; project; scale; attention_gain; up; down; mlp_gain } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let batch = (Value.dims x).:(0) in
    let time = (Value.dims x).:(1) in
    let precision = execution.precision in
    let normalize = rms_norm ~precision [@fox] in
    let rotate x =
      (Fox_nn.Rotary.apply ~layout:`Interleaved [@fox]) rope (Value.cast x Float32)
      |> (Precision.cast ~precision [@fox])
    in
    let project_at i ~weight =
      let key =
        Value.slice keys ~dim:0 ~start:i ~stop:(i + 1) |> Value.reshape ~dims:[::]
      in
      (linear ~precision [@fox]) ~key ~weight
    in
    let split heads x =
      Value.reshape x ~dims:[: batch; time; heads; config.depth :]
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    in
    let query = project_at 0 ~weight:query x |> split config.heads |> rotate in
    let key = project_at 1 ~weight:key x |> split config.kv_heads |> rotate in
    let value = project_at 2 ~weight:value x |> split config.kv_heads in
    let attended =
      (attention ~execution [@fox]) ~scale ~query ~key ~value
      |> Value.reshape ~dims:(Value.dims x)
      |> project_at 3 ~weight:project
      |> normalize ~gain:attention_gain
    in
    let x = Value.add x attended in
    let hidden = project_at 4 ~weight:up x |> (Fox_nn.relu [@fox]) in
    Value.mul hidden hidden
    |> project_at 5 ~weight:down
    |> normalize ~gain:mlp_gain
    |> Value.add x
  ;;
end

module Blocks = struct
  type t =
    | Unrolled of Block.t iarray
    | Stacked of Block.t

  let length = function
    | Unrolled blocks -> Iarray.length blocks
    | Stacked blocks -> (Value.dims blocks.query).:(0)
  ;;

  (* Keep the numbered keys of existing checkpoints. In a scanned run each block field has
     one leading layer dimension from initialization through the optimizer update. *)
  let tree_of_t = function
    | Unrolled blocks ->
      Iarray.mapi blocks ~f:(fun i b -> Int.to_string i, Block.tree_of_t b)
      |> Iarray.to_list
      |> String.Map.of_alist_exn
      |> Value_tree.node
    | Stacked blocks -> Fox.Spec.node [ "stacked", Block.tree_of_t blocks ]
  ;;

  let t_of_tree tree =
    match Value_tree.find tree "stacked" with
    | None ->
      Unrolled
        (Iarray.init (Value_tree.num_children_exn tree) ~f:(fun i ->
           Value_tree.get_exn tree (Int.to_string i) |> Block.t_of_tree))
    | Some params ->
      if Value_tree.num_children_exn tree <> 1
      then invalid_arg "CloverLM: mixed block layouts";
      Stacked (Block.t_of_tree params)
  ;;
end

let blocks_spec = Fox.Spec.tree (module Blocks)

type t =
  { embedding : Value.t [@shape [ vocabulary; width ]]
  ; blocks : (Blocks.t[@fox.spec blocks_spec])
  ; final_gain : Value.t [@shape [ width ]]
  }
[@@deriving fox]

let unrolled (config : Config.t) ~block =
  Blocks.Unrolled
    (Iarray.init config.layers ~f:(fun i -> Block.create config ~weight:(block i)))
;;

let create_with ~config ~embedding ~blocks =
  let width = Config.width config in
  { embedding = embedding ~input:width ~output:config.vocabulary
  ; blocks
  ; final_gain = gain width
  }
;;

let create ~config ~seed =
  Config.validate config;
  let key = Fox_random.key seed in
  let key i = Fox_random.fold_in key i in
  let block i =
    let rng = key (i + 1) in
    fun j -> matrix (Fox_random.fold_in rng j)
  in
  create_with ~config ~embedding:(matrix (key 0)) ~blocks:(unrolled config ~block)
;;

let initial_spec config =
  let width = Fox.Dim.const (Config.width config) in
  let vocabulary = Fox.Dim.const config.vocabulary in
  Fox.Spec.tree
    (Fox.Spec.treeable fox_spec)
    ~schema:
      (Node
         [ "embedding", Tensor (Some [ vocabulary; width ])
         ; "final_gain", Tensor (Some [ width ])
         ])
;;

(* The scan input contains only random keys. Bind the block dimensions to the
   configuration since the input has no width or head axes to infer them from. *)
let initial_block_spec config =
  let width = Fox.Dim.const (Config.width config) in
  let kv = Fox.Dim.const (Config.kv_width config) in
  let hidden = Fox.Dim.const (4 * Config.width config) in
  let heads = Fox.Dim.const config.heads in
  let one = Fox.Dim.const 1 in
  Fox.Spec.tree
    (module Block)
    ~schema:
      (Node
         [ "query", Tensor (Some [ width; width ])
         ; "key", Tensor (Some [ kv; width ])
         ; "value", Tensor (Some [ kv; width ])
         ; "project", Tensor (Some [ width; width ])
         ; "scale", Tensor (Some [ one; heads; one; one ])
         ; "attention_gain", Tensor (Some [ width ])
         ; "up", Tensor (Some [ hidden; width ])
         ; "down", Tensor (Some [ width; hidden ])
         ; "mlp_gain", Tensor (Some [ width ])
         ])
;;

let%fox create_from_key
  ~(config : (Config.t[@static]))
  ~(scan : (bool[@static]))
  (key : (Value.t[@shape []]))
  : (t[@fox.spec initial_spec config])
  =
  Config.validate config;
  let per_block = 6 in
  let keys = Value.random_bits ~dims:[: 1 + (per_block * config.layers) :] key in
  let weight keys index ~input ~output =
    let key =
      Value.slice keys ~dim:0 ~start:index ~stop:(index + 1) |> Value.reshape ~dims:[::]
    in
    (Fox_random.normal_from_key ~std:0.02 ~dims:[: output; input :] [@fox]) key
  in
  (* Keep key zero for the embedding. Both layouts use the next six keys in projection
     order for each layer, independent of the optimizer layout. *)
  let blocks =
    match scan with
    | false -> unrolled config ~block:(fun i j -> weight keys (1 + (per_block * i) + j))
    | true ->
      let%fox initialize ~(carry : unit) ~(input : (Value.t[@shape [ 6 ]]))
        : carry:unit * output:(Block.t[@fox.spec initial_block_spec config])
        =
        ~carry, ~output:(Block.create config ~weight:(weight input))
      in
      let block_keys =
        Value.slice keys ~dim:0 ~start:1 ~stop:(1 + (per_block * config.layers))
        |> Value.reshape ~dims:[: config.layers; per_block :]
      in
      let ~carry:(), ~outputs = Fox.Control.scan initialize ~init:() block_keys in
      Blocks.Stacked outputs
  in
  create_with ~config ~embedding:(weight keys 0) ~blocks
;;

let stack model =
  match model.blocks with
  | Stacked _ -> model
  | Unrolled xs -> { model with blocks = Stacked (Fox.stack_host (module Block) xs) }
;;

let%fox run
  ~(diagnostic : (bool[@static]))
  ~(config : (Config.t[@static]))
  ~(execution : (Execution.t[@static]))
  ~(key : (Value.t[@shape []]))
  ({ embedding; blocks; final_gain } : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : logits:(Value.t[@shape [ batch; time; vocabulary ]]) * auxiliary:(Value.t[@shape []])
  =
  Config.validate config;
  let time = (Value.dims ids).:(1) in
  if time = 0 || time > config.context
  then invalid_arg "CloverLM: context length outside the configured range";
  if Blocks.length blocks <> config.layers
     || not
          (Iarray.equal
             Int.equal
             (Value.dims embedding)
             [: config.vocabulary; Config.width config :])
  then invalid_arg "CloverLM: configuration and parameter shapes disagree";
  let precision = execution.precision in
  let keys =
    let dims = [: 6 * config.layers :] in
    match precision with
    | Custom _ -> Value.random_bits ~dims key
    | Float32 when execution.fused_attention ->
      invalid_arg "CloverLM: fused attention requires Bfloat16 products"
    | Float32 | Bfloat16 -> Value.broadcast key ~dims
  in
  let rope = Fox_nn.Rotary.create ~theta:1024. ~time ~depth:config.depth () in
  let block = Block.forward ~config ~execution ~rope in
  let%fox step
    ~(carry : (Value.t[@shape [ batch; time; width ]]))
    ~(input : weights:Block.t * keys:(Value.t[@shape [ 6 ]]))
    : carry:(Value.t[@shape [ batch; time; width ]])
      * output:(Value.t option[@fox.spec Fox.Spec.option Fox.Spec.scalar])
    =
    let ~weights, ~keys = input in
    let carry = (block [@fox]) ~keys weights carry in
    (* The parity probe deliberately reads one learned weight in every layer. Ordinary
       training emits no per-layer output. *)
    let output =
      if diagnostic
      then (
        let gain = Value.broadcast final_gain ~dims:(Value.dims carry) in
        let entries = Iarray.fold (Value.dims carry) ~init:config.layers ~f:( * ) in
        Value.O.(gain * (carry * carry))
        |> Value.sum ~dims:`All ~keep_dims:false
        |> fun energy -> Some (Value.scale energy (1. /. Float.of_int entries)))
      else None
    in
    ~carry, ~output
  in
  let step = if execution.checkpoint then Fox.remat step else step in
  let input = (Fox_nn.embedding [@fox]) ~weight:embedding ids in
  let zero = Value.of_float ~type_:Float32 0. in
  let ~carry:hidden, ~auxiliary =
    match blocks with
    | Unrolled blocks ->
      Iarray.foldi
        blocks
        ~init:(~carry:input, ~auxiliary:zero)
        ~f:(fun i (~carry, ~auxiliary) weights ->
          let keys = Value.slice keys ~dim:0 ~start:(6 * i) ~stop:(6 * (i + 1)) in
          let ~carry, ~output = (step [@fox]) ~carry ~input:(~weights, ~keys) in
          ( ~carry
          , ~auxiliary:(Option.value_map
                          output
                          ~default:auxiliary
                          ~f:(Value.add auxiliary)) ))
    | Stacked weights ->
      let keys = Value.reshape keys ~dims:[: config.layers; 6 :] in
      let ~carry, ~outputs = Fox.Control.scan step ~init:input (~weights, ~keys) in
      let auxiliary =
        Option.value_map outputs ~default:zero ~f:(Value.sum ~dims:`All ~keep_dims:false)
      in
      ~carry, ~auxiliary
  in
  let head_precision =
    match precision with
    | Float32 -> Precision.Float32
    | Bfloat16 | Custom _ -> Precision.Bfloat16
  in
  let logits =
    (rms_norm ~precision:Float32 [@fox]) ~gain:final_gain hidden
    |> (linear ~precision:head_precision [@fox]) ~key ~weight:embedding
    |> fun logits -> Value.cast logits Float32
  in
  ~logits, ~auxiliary
;;

let%fox forward
  ~(config : (Config.t[@static]))
  ~(execution : (Execution.t[@static]))
  ~(key : (Value.t[@shape []]))
  (params : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let ~logits, ~auxiliary:_ =
    (run ~diagnostic:false ~config ~execution [@fox]) ~key params ids
  in
  logits
;;

module For_testing = struct
  let%fox with_readout
    ~(config : (Config.t[@static]))
    ~(execution : (Execution.t[@static]))
    ~(key : (Value.t[@shape []]))
    (params : t)
    (ids : (Value.t[@shape [ batch; time ]]))
    : logits:(Value.t[@shape [ batch; time; vocabulary ]])
      * auxiliary:(Value.t[@shape []])
    =
    (run ~diagnostic:true ~config ~execution [@fox]) ~key params ids
  ;;
end
