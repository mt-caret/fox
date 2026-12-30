open! Core
open! Ox
open! Fox_core

module Config = struct
  type t =
    { width : int
    ; depth : int
    ; vocabulary : int
    ; layers : int
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    ; ngram : Ngram.Config.t option
    }
  [@@deriving sexp_of]

  let reference =
    { width = 768
    ; depth = 128
    ; vocabulary = 50_304
    ; layers = 12
    ; fused = true
    ; bf16 = true
    ; online_loss = true
    ; ngram = None
    }
  ;;

  let tiny =
    { width = 16
    ; depth = 8
    ; vocabulary = 32
    ; layers = 2
    ; fused = false
    ; bf16 = false
    ; online_loss = false
    ; ngram = None
    }
  ;;

  let validate
    ({ width; depth; vocabulary; layers; fused; bf16; online_loss; ngram } as t)
    =
    if depth < 8
       || depth % 4 <> 0
       || width <= 0
       || width > Int.max_value / 4
       || width % depth <> 0
       || vocabulary <= 0
       || layers <= 0
       || layers > Int.max_value / 4
       || Option.exists ngram ~f:(fun cfg -> cfg.channels > width)
       || ((fused || online_loss) && not bf16)
    then raise_s [%message "Invalid speedrun architecture" (t : t)]
  ;;
end

module Matrices = struct
  type t =
    { attention : Value.t [@shape [ 4 * layers; width; width ]]
    ; up : Value.t [@shape [ layers; 4 * width; width ]]
    ; down : Value.t [@shape [ layers; width; 4 * width ]]
    }
  [@@deriving fox]
end

module Auxiliary = struct
  type t =
    { embedding : Value.t [@shape [ vocabulary; width ]]
    ; head : Value.t [@shape [ vocabulary; width ]]
    ; gains : Value.t [@shape [ norms; width ]]
    }
  [@@deriving fox]
end

type t =
  { matrices : Matrices.t
  ; auxiliary : Auxiliary.t
  ; memory :
      (Ngram.Table.t option
      [@fox.spec Fox.Spec.option (Fox.Spec.tree (module Ngram.Table))])
  }
[@@deriving fox]

let fill dims x = Tensor.Typed.F32.create ~dims (F32.unbox x) |> Value.of_typed_tensor

let create ~(config : Config.t) ~seed =
  Config.validate config;
  let { Config.width
      ; depth = _
      ; vocabulary
      ; layers
      ; fused = _
      ; bf16 = _
      ; online_loss = _
      ; ngram
      }
    =
    config
  in
  let key = Fox_random.key seed in
  let sample ~std ~dims stream =
    Fox_random.normal ~type_:Float32 ~std ~dims (Fox_random.fold_in key stream)
  in
  let std = Float.sqrt (0.33 /. Float.of_int width) in
  let attention =
    let qkv = sample ~std ~dims:[: 3 * layers; width; width :] 1 in
    let out = fill [: layers; width; width :] 0.s in
    eval ~f:(fun () -> Value.concat [ qkv; out ] ~dim:0)
  in
  let up = sample ~std ~dims:[: layers; 4 * width; width :] 2 in
  let down = fill [: layers; width; 4 * width :] 0.s in
  let embedding = sample ~std:1. ~dims:[: vocabulary; width :] 3 in
  let head = fill [: vocabulary; width :] 0.s in
  let gains = fill [: (2 * layers) + 2; width :] 1.s in
  let memory = Option.map ngram ~f:Ngram.Table.create in
  { matrices = { attention; up; down }; auxiliary = { embedding; head; gains }; memory }
;;

(* Frequencies are negative for clockwise rotations. The remaining pairs carry content
   without any position dependence. *)
let positions ~time ~depth =
  let frequencies =
    Iarray.init (depth / 2) ~f:(fun i ->
      let count = depth / 4 in
      if i >= count
      then 0.s
      else Float32.of_float Float.(-1. /. (1024. ** (of_int i /. of_int Int.(count - 1)))))
  in
  Fox_nn.Rotary.of_frequencies ~time frequencies
;;

let%fox round_activation ~(bf16 : (bool[@static])) (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  match bf16 with
  | true -> Value.cast x Bfloat16
  | false -> x
;;

let%fox linear
  ~(bf16 : (bool[@static]))
  ~(weight : (Value.t[@shape [ outputs; inputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let round = round_activation ~bf16 [@fox] in
  let weight = Value.transpose (round weight) in
  (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight (round x)
;;

let%fox attention
  ~(config : (Config.t[@static]))
  ~(project : (Value.t[@shape [ width; width ]]))
  (position : Fox_nn.Rotary.t)
  (qkv : (Value.t[@shape [ batch; time; 3 * width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let { Config.depth
      ; width
      ; layers = _
      ; vocabulary = _
      ; fused
      ; bf16
      ; online_loss = _
      ; ngram = _
      }
    =
    config
  in
  let heads = width / depth in
  let dims = Value.dims qkv in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let split i =
    Value.slice qkv ~dim:2 ~start:(i * width) ~stop:((i + 1) * width)
    |> Value.reshape ~dims:[: batch; time; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  let normalize x =
    let weight = fill [: depth :] 1.s in
    (Fox_nn.rms_norm ~eps:0x1p-23 () [@fox]) ~weight (Value.cast x Float32)
    |> (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) position
  in
  let query =
    normalize (split 0) |> fun q -> Value.scale q (0.12 *. Float.sqrt (Float.of_int depth))
  in
  let key = normalize (split 1) in
  let value = split 2 in
  let round = round_activation ~bf16 [@fox] in
  let y =
    match fused with
    | true ->
      let pack x =
        round x
        |> Value.permute ~axes:[: 0; 2; 1; 3 :]
        |> Value.reshape ~dims:[: batch; time; 1; heads; depth :]
      in
      Value.concat [ pack query; pack key; pack value ] ~dim:2
      |> (Fox_nn.fused_causal_attention ~dropout:0. [@fox])
    | false ->
      (Fox_nn.scaled_dot_product_attention ~causal:true ~precision:`Highest () [@fox])
        ~query
        ~key
        ~value:(Value.cast value Float32)
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
      |> round
  in
  Value.reshape y ~dims:[: batch; time; width :] |> (linear ~bf16 [@fox]) ~weight:project
;;

let%fox features
  ~(config : (Config.t[@static]))
  ?(hashes : Ngram.Hashes.t option)
  ({ matrices = { attention = projections; up; down }
   ; auxiliary = { embedding; head = _; gains }
   ; memory
   } :
    t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  Config.validate config;
  let { Config.width
      ; depth
      ; vocabulary = _
      ; layers
      ; fused = _
      ; bf16
      ; online_loss = _
      ; ngram
      }
    =
    config
  in
  let time = (Value.dims ids).:(1) in
  let positions = positions ~time ~depth in
  let linear = linear ~bf16 [@fox] in
  let round = round_activation ~bf16 [@fox] in
  let slice ?(length = 1) x ~start ~dims =
    Value.slice x ~dim:0 ~start ~stop:(start + length) |> Value.reshape ~dims
  in
  let norm i x =
    let gain = slice gains ~start:i ~dims:[: width :] in
    (Fox_nn.rms_norm ~eps:0x1p-23 () [@fox]) ~weight:gain (Value.cast x Float32) |> round
  in
  let inject =
    match ngram, memory, hashes with
    | None, None, None -> Fn.id
    | ( Some { signs; channels; rows_per_channel = _; peak = _ }
      , Some { weights }
      , Some hashes ) ->
      let unchanged = ~before:0, ~after:0 in
      let padding = [: unchanged; unchanged; ~before:0, ~after:(width - channels) :] in
      let residual =
        (Ngram.read [@fox]) ~signs ~weights hashes
        |> (fun x -> Value.scale x 0.05)
        |> round
        |> Value.pad ~padding
      in
      Value.add residual
    | _ -> invalid_arg "Ngram: training inputs and parameters must use the same table"
  in
  let block i x =
    let x = inject x in
    let qkv = slice projections ~start:(3 * i) ~length:3 ~dims:[: 3 * width; width :] in
    let project = slice projections ~start:((3 * layers) + i) ~dims:[: width; width :] in
    let expand = slice up ~start:i ~dims:[: 4 * width; width :] in
    let contract = slice down ~start:i ~dims:[: width; 4 * width :] in
    let attended =
      norm ((2 * i) + 1) x
      |> linear ~weight:qkv
      |> (attention ~config [@fox]) ~project positions
    in
    let x = Value.add x attended in
    let h = norm ((2 * i) + 2) x |> linear ~weight:expand |> (Fox_nn.relu [@fox]) in
    Value.add x (linear ~weight:contract (Value.mul h h))
  in
  let initial = (Fox_nn.embedding [@fox]) ~weight:embedding ids |> norm 0 in
  List.fold (List.range 0 layers) ~init:initial ~f:(fun x i -> block i x)
  |> norm ((2 * layers) + 1)
;;

let%fox cap (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape [ batch; time; classes ]])
  =
  let x = Value.cast logits Float32 in
  let base = Value.scalar_like x 225. |> Value.broadcast ~dims:(Value.dims x) in
  Value.div (Value.scale x 15.) (Value.sqrt (Value.add base (Value.mul x x)))
;;

let%fox forward
  ~(config : (Config.t[@static]))
  ?(hashes : Ngram.Hashes.t option)
  (params : t)
  (inputs : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let x = (features ~config [@fox]) ?hashes params inputs in
  (linear ~bf16:config.bf16 [@fox]) ~weight:params.auxiliary.head x |> (cap [@fox])
;;

let%fox loss
  ~(config : (Config.t[@static]))
  ?(hashes : Ngram.Hashes.t option)
  (params : t)
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape []])
  =
  let logits = (forward ~config [@fox]) ?hashes params inputs in
  match config.online_loss with
  | true ->
    (Fox_loss.Sparse.online_cross_entropy () [@fox]) ~targets (Value.cast logits Bfloat16)
  | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
;;
