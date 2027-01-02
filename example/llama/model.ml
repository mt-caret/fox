open! Core
open! Ox
open! Fox_core
module Kv = Fox_nn.Kv_cache

(* Hugging Face stores each projection as [outputs, inputs]. Leave the host weights in
   that order so XLA can choose the matrix product layout. *)
let%fox project
  ~(weight : (Value.t[@shape [ outputs; inputs ]]))
  (x : (Value.t[@shape [ batch; steps; inputs ]]))
  : (Value.t[@shape [ batch; steps; outputs ]])
  =
  (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight:(Value.transpose weight) x
;;

module Layer = struct
  type t =
    { pre : Value.t [@shape [ width ]]
    ; query : Value.t [@shape [ width; width ]]
    ; key : Value.t [@shape [ kv_width; width ]]
    ; value : Value.t [@shape [ kv_width; width ]]
    ; output : Value.t [@shape [ width; width ]]
    ; post : Value.t [@shape [ width ]]
    ; gate : Value.t [@shape [ intermediate; width ]]
    ; up : Value.t [@shape [ intermediate; width ]]
    ; down : Value.t [@shape [ width; intermediate ]]
    }
  [@@deriving fox]

  let%fox forward
    ~(config : (Config.t[@static]))
    ~(mode : ([ `Prefill | `Decode ][@static]))
    (layer : t)
    (table : Fox_nn.Rotary.t)
    (cache : Kv.t)
    (x : (Value.t[@shape [ batch; steps; width ]]))
    : (Value.t[@shape [ batch; steps; width ]]) * Kv.t
    =
    let dims = Value.dims x in
    let batch, steps = dims.:(0), dims.:(1) in
    let positions =
      match mode with
      | `Prefill -> Value.indices (Iarray.init steps ~f:Fn.id)
      | `Decode -> (Kv.length [@fox]) cache |> Value.reshape ~dims:[: 1 :]
    in
    let norm = Fox_nn.rms_norm ~eps:config.eps () [@fox] in
    let y = norm ~weight:layer.pre x in
    let heads ~weight count =
      (project [@fox]) ~weight y
      |> Value.reshape ~dims:[: batch; steps; count; config.depth :]
    in
    let rotate x =
      let swap = Value.permute ~axes:[: 0; 2; 1; 3 :] in
      swap x
      |> (Fox_nn.Rotary.apply_at ~layout:`Split_half [@fox]) table ~positions
      |> swap
    in
    let query = heads ~weight:layer.query config.heads |> rotate in
    let key = heads ~weight:layer.key config.kv_heads |> rotate in
    let value = heads ~weight:layer.value config.kv_heads in
    let cache = (Kv.append [@fox]) cache ~key ~value in
    let attended =
      match mode with
      | `Prefill ->
        (Fox_nn.grouped_causal_attention ~precision:`Highest () [@fox]) ~query ~key ~value
      | `Decode -> (Kv.attend_last ~precision:`Highest () [@fox]) cache ~query
    in
    let x =
      Value.reshape attended ~dims |> (project [@fox]) ~weight:layer.output |> Value.add x
    in
    let y = norm ~weight:layer.post x in
    let gate = (project [@fox]) ~weight:layer.gate y in
    let up = (project [@fox]) ~weight:layer.up y in
    let x =
      (Fox_nn.swiglu [@fox]) ~gate ~up
      |> (project [@fox]) ~weight:layer.down
      |> Value.add x
    in
    x, cache
  ;;
end

module Stack (T : Treeable.S) = struct
  module Elements = struct
    type t = T.t iarray

    let tree_of_t layers =
      Iarray.mapi layers ~f:(fun i layer -> Int.to_string i, T.tree_of_t layer)
      |> Iarray.to_list
      |> String.Map.of_alist_exn
      |> Value_tree.node
    ;;

    let t_of_tree tree =
      Iarray.init (Value_tree.num_children_exn tree) ~f:(fun i ->
        Value_tree.get_exn tree (Int.to_string i) |> T.t_of_tree)
    ;;
  end

  include Elements

  let fox_spec = Fox.Spec.tree (module Elements)
end

module Layers = Stack (Layer)
module Cache = Stack (Kv)

type t =
  { tokens : Value.t [@shape [ vocabulary; width ]]
  ; layers : Layers.t
  ; final_norm : Value.t [@shape [ width ]]
  ; classifier : Value.t [@shape [ vocabulary; width ]]
  ; rotary : Fox_nn.Rotary.t
  }
[@@deriving fox]

let of_tensors_exn (config : Config.t) tensors =
  let weight name dims =
    let tensor =
      match Map.find tensors name with
      | Some tensor -> tensor
      | None -> raise_s [%message "Missing Llama weight" (name : string)]
    in
    let expected : Shape.t = { dims; type_ = T Float32 } in
    let actual = Tensor.shape tensor in
    if not (Shape.equal actual expected)
    then
      raise_s
        [%message
          "Unexpected Llama weight"
            (name : string)
            (expected : Shape.t)
            (actual : Shape.t)];
    Value.of_tensor tensor
  in
  let layer i : Layer.t =
    let get suffix dims =
      weight [%string "model.layers.%{i#Int}.%{suffix}.weight"] dims
    in
    let d = config.width in
    let kv = config.depth * config.kv_heads in
    let h = config.intermediate in
    { pre = get "input_layernorm" [: d :]
    ; query = get "self_attn.q_proj" [: d; d :]
    ; key = get "self_attn.k_proj" [: kv; d :]
    ; value = get "self_attn.v_proj" [: kv; d :]
    ; output = get "self_attn.o_proj" [: d; d :]
    ; post = get "post_attention_layernorm" [: d :]
    ; gate = get "mlp.gate_proj" [: h; d :]
    ; up = get "mlp.up_proj" [: h; d :]
    ; down = get "mlp.down_proj" [: d; h :]
    }
  in
  let count = Map.length tensors in
  if count < 3 || (count - 3) % 9 <> 0 || (count - 3) / 9 <> config.layers
  then
    raise_s
      [%message
        "Unexpected number of Llama weights" (count : int) ~layers:(config.layers : int)];
  let dims = [: config.vocabulary; config.width :] in
  let tokens = weight "model.embed_tokens.weight" dims in
  let final_norm = weight "model.norm.weight" [: config.width :] in
  let classifier = weight "lm_head.weight" dims in
  let layers = Iarray.init config.layers ~f:layer in
  let rotary =
    Fox_nn.Rotary.create ~theta:config.theta ~time:config.context ~depth:config.depth ()
  in
  { tokens; final_norm; classifier; layers; rotary }
;;

let load directory =
  Or_error.try_with (fun () ->
    let config = Config.load_exn (Filename.concat directory "config.json") in
    let path = Filename.concat directory "model.safetensors" in
    let { Fox_safetensors.tensors; metadata = _ } = Fox_safetensors.load_exn path in
    config, of_tensors_exn config tensors)
;;

let%fox run
  ~(config : (Config.t[@static]))
  (model : t)
  ?(cache : Cache.t option)
  (ids : (Value.t[@shape [ batch; steps ]]))
  : logits:(Value.t[@shape [ batch; steps; vocabulary ]]) * cache:Cache.t
  =
  let initial = (Fox_nn.embedding [@fox]) ~weight:model.tokens ids in
  let hidden, cache =
    Iarray.fold_mapi model.layers ~init:initial ~f:(fun i x layer ->
      let mode, state =
        match cache with
        | None ->
          ( `Prefill
          , Kv.empty
              ~type_:Float32
              ~batch:(Value.dims ids).:(0)
              ~capacity:config.context
              ~kv_heads:config.kv_heads
              ~depth:config.depth )
        | Some layers -> `Decode, layers.:(i)
      in
      (Layer.forward ~config ~mode [@fox]) layer model.rotary state x)
  in
  let logits =
    (Fox_nn.rms_norm ~eps:config.eps () [@fox]) ~weight:model.final_norm hidden
    |> (project [@fox]) ~weight:model.classifier
  in
  ~logits, ~cache
;;

let%fox prefill
  ~(config : (Config.t[@static]))
  (model : t)
  (ids : (Value.t[@shape [ batch; steps ]]))
  : logits:(Value.t[@shape [ batch; steps; vocabulary ]]) * cache:Cache.t
  =
  (run ~config [@fox]) model ids
;;

let%fox decode
  ~(config : (Config.t[@static]))
  (model : t)
  (cache : Cache.t)
  (ids : (Value.t[@shape [ batch; 1 ]]))
  : logits:(Value.t[@shape [ batch; 1; vocabulary ]]) * cache:Cache.t
  =
  (run ~config [@fox]) model ~cache ids
;;
