open! Core
open! Fox_core

module Config = struct
  type t =
    { context : int
    ; width : int
    ; heads : int
    ; layers : int
    ; vocabulary : int
    ; dropout : float
    ; fused_attention : bool
    ; fused_layer_norm : bool
    ; bf16_residual : bool
    ; tanh_gelu : bool
    ; online_loss : bool
    }
  [@@deriving sexp_of]

  let validate
    ({ context
     ; width
     ; heads
     ; layers
     ; vocabulary
     ; dropout
     ; fused_attention = _
     ; fused_layer_norm = _
     ; bf16_residual = _
     ; tanh_gelu = _
     ; online_loss = _
     } as config)
    =
    if context <= 0
       || width <= 0
       || heads <= 0
       || width % heads <> 0
       || layers <= 0
       || vocabulary <= 0
       || not Float.(dropout >= 0. && dropout < 1.)
    then raise_s [%message "Invalid nanoGPT configuration" (config : t)]
  ;;
end

let gain width =
  Tensor.Typed.create Float32 ~dims:[: width :] 1.0s |> Value.of_typed_tensor
;;

let%fox normalize
  ~(config : (Config.t[@static]))
  ~(weight : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  match config.fused_layer_norm with
  | true -> (Fox_nn.fused_layer_norm () [@fox]) ~weight x
  | false -> (Fox_nn.layer_norm () [@fox]) ~weight (Value.cast x Float32)
;;

let%fox linear
  ~(bf16 : (bool[@static]))
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let linear = Fox_nn.linear ~precision:`Highest () [@fox] in
  match bf16 with
  | false -> linear ~weight x
  | true -> linear ~weight:(Value.cast weight Bfloat16) (Value.cast x Bfloat16)
;;

let%fox dropout
  ~(rate : (float[@static]))
  ?(key : (Value.t[@shape []]) option)
  (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  match key with
  | None -> x
  | Some key ->
    let mask = (Fox_random.dropout_mask_from_key ~rate ~dims:(Value.dims x) [@fox]) key in
    (Fox_random.dropout ~rate [@fox]) ~mask x
;;

module Block = struct
  type t =
    { attention_gain : Value.t [@shape [ width ]]
    ; qkv : Value.t [@shape [ width; 3 * width ]]
    ; project : Value.t [@shape [ width; width ]]
    ; mlp_gain : Value.t [@shape [ width ]]
    ; expand : Value.t [@shape [ width; 4 * width ]]
    ; contract : Value.t [@shape [ 4 * width; width ]]
    }
  [@@deriving fox]

  let create ~width ~layers key =
    let residual_std = 0.02 /. Float.sqrt (Float.of_int (2 * layers)) in
    let weight ?(std = 0.02) ~input ~output id =
      Fox_random.normal
        ~type_:Float32
        ~std
        ~dims:[: input; output :]
        (Fox_random.fold_in key id)
    in
    { attention_gain = gain width
    ; qkv = weight 0 ~input:width ~output:(3 * width)
    ; project = weight 1 ~input:width ~output:width ~std:residual_std
    ; mlp_gain = gain width
    ; expand = weight 2 ~input:width ~output:(4 * width)
    ; contract = weight 3 ~input:(4 * width) ~output:width ~std:residual_std
    }
  ;;

  let%fox forward
    ~(config : (Config.t[@static]))
    ~(bf16 : (bool[@static]))
    ?(keys : (Value.t[@shape [ 3 ]]) option)
    ({ attention_gain; qkv; project; mlp_gain; expand; contract } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let batch = (Value.dims x).:(0) in
    let time = (Value.dims x).:(1) in
    let width = config.width in
    let heads = config.heads in
    let depth = width / heads in
    let norm = normalize ~config [@fox] in
    let linear = linear ~bf16 [@fox] in
    let key i =
      Option.map keys ~f:(fun keys ->
        Value.slice keys ~dim:0 ~start:i ~stop:(i + 1) |> Value.reshape ~dims:[::])
    in
    let drop i = (dropout ~rate:config.dropout [@fox]) ?key:(key i) in
    let qkv = norm ~weight:attention_gain x |> linear ~weight:qkv in
    let attention =
      match config.fused_attention with
      | true ->
        Value.reshape qkv ~dims:[: batch; time; 3; heads; depth :]
        |> (Fox_nn.fused_causal_attention ~dropout:config.dropout [@fox]) ?key:(key 0)
      | false ->
        let split i =
          Value.slice qkv ~dim:2 ~start:(i * width) ~stop:((i + 1) * width)
          |> Value.reshape ~dims:[: batch; time; heads; depth :]
          |> Value.permute ~axes:[: 0; 2; 1; 3 :]
        in
        let weights =
          (Fox_nn.attention_weights ~precision:`Highest ~causal:true () [@fox])
            ~query:(split 0)
            ~key:(split 1)
          |> drop 0
        in
        Value.matmul ~precision:`Highest weights (split 2)
        |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    in
    let attended =
      attention
      |> Value.reshape ~dims:[: batch; time; width :]
      |> linear ~weight:project
      |> drop 1
    in
    let residual x =
      match config.bf16_residual with
      | true -> x
      | false -> Value.cast x Float32
    in
    let x = Value.add x (residual attended) in
    let activation =
      match config.tanh_gelu with
      | true -> Fox_nn.gelu_tanh
      | false -> Fox_nn.gelu ~approximate:false ()
    in
    norm ~weight:mlp_gain x
    |> linear ~weight:expand
    |> (activation [@fox])
    |> linear ~weight:contract
    |> drop 2
    |> residual
    |> Value.add x
  ;;
end

module Blocks = struct
  type t = Block.t iarray

  let tree_of_t blocks =
    Iarray.mapi blocks ~f:(fun i b -> Int.to_string i, Block.tree_of_t b)
    |> Iarray.to_list
    |> String.Map.of_alist_exn
    |> Value_tree.node
  ;;

  let t_of_tree tree =
    Iarray.init (Value_tree.num_children_exn tree) ~f:(fun i ->
      Value_tree.get_exn tree (Int.to_string i) |> Block.t_of_tree)
  ;;
end

let blocks_spec = Fox.Spec.tree (module Blocks)

type t =
  { tokens : Value.t [@shape [ vocabulary; width ]]
  ; positions : Value.t [@shape [ context; width ]]
  ; blocks : (Blocks.t[@fox.spec blocks_spec])
  ; final_gain : Value.t [@shape [ width ]]
  }
[@@deriving fox]

let create ~config ~seed =
  Config.validate config;
  let { Config.context; width; layers; vocabulary; _ } = config in
  let key = Fox_random.key seed in
  let key i = Fox_random.fold_in key i in
  let embed i ~rows =
    Fox_random.normal ~type_:Float32 ~std:0.02 ~dims:[: rows; width :] (key i)
  in
  { tokens = embed 0 ~rows:vocabulary
  ; positions = embed 1 ~rows:context
  ; blocks = Iarray.init layers ~f:(fun i -> Block.create ~width ~layers (key (i + 2)))
  ; final_gain = gain width
  }
;;

let%fox hidden
  ~(config : (Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ?(key : (Value.t[@shape []]) option)
  ({ tokens; positions; blocks; final_gain } : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  Config.validate config;
  if config.bf16_residual && not bf16
  then invalid_arg "nanoGPT: residuals require Bfloat16 products";
  if config.fused_layer_norm && not bf16
  then invalid_arg "nanoGPT: fused layer normalization requires Bfloat16 products";
  let time = (Value.dims ids).:(1) in
  if Iarray.length blocks <> config.layers
     || (not
           (Iarray.equal
              Int.equal
              (Value.dims tokens)
              [: config.vocabulary; config.width :]))
     || not
          (Iarray.equal
             Int.equal
             (Value.dims positions)
             [: config.context; config.width :])
  then invalid_arg "nanoGPT: configuration and parameter shapes disagree";
  if time > config.context then invalid_arg "nanoGPT: input exceeds context length";
  let positions =
    if time = config.context
    then positions
    else Value.slice positions ~dim:0 ~start:0 ~stop:time
  in
  (* One stream yields one key per dropout site, including attention probabilities and
     both residual branches in every block. *)
  let keys =
    if Float.equal config.dropout 0.
    then None
    else Option.map key ~f:(Value.random_bits ~dims:[: 1 + (3 * config.layers) :])
  in
  let key =
    Option.map keys ~f:(fun keys ->
      Value.slice keys ~dim:0 ~start:0 ~stop:1 |> Value.reshape ~dims:[::])
  in
  let words = (Fox_nn.embedding [@fox]) ~weight:tokens ids in
  let h = Value.add words (Value.broadcast positions ~dims:(Value.dims words)) in
  let h = (dropout ~rate:config.dropout [@fox]) ?key h in
  let h =
    match config.bf16_residual with
    | true -> Value.cast h Bfloat16
    | false -> h
  in
  let block = Block.forward ~config ~bf16 [@fox] in
  let h =
    Iarray.foldi blocks ~init:h ~f:(fun i h b ->
      let start = 1 + (3 * i) in
      let keys = Option.map keys ~f:(Value.slice ~dim:0 ~start ~stop:(start + 3)) in
      block ?keys b h)
  in
  (normalize ~config [@fox]) ~weight:final_gain h
;;

let%fox forward
  ~(config : (Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ?(key : (Value.t[@shape []]) option)
  (model : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  (hidden ~config ~bf16 [@fox]) ?key model ids
  |> (linear ~bf16 [@fox]) ~weight:(Value.transpose model.tokens)
  |> fun logits -> Value.cast logits Float32
;;

let%fox sampled_logits
  ~(config : (Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ?(key : (Value.t[@shape []]) option)
  ~(candidate_ids : (Value.t[@shape [ classes ]]))
  (model : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; classes ]])
  =
  let rows = Value.gather model.tokens ~dim:0 ~indices:candidate_ids in
  (hidden ~config ~bf16 [@fox]) ?key model ids
  |> (linear ~bf16 [@fox]) ~weight:(Value.transpose rows)
  |> fun logits -> Value.cast logits Float32
;;
