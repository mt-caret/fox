open! Core
open! Ox
open! Fox_core

module Config = struct
  type t =
    { width : int
    ; depth : int
    ; vocabulary : int
    ; layers : int
    ; attention_layers : [ `All | `At of (int * [ `Wide | `Narrow ]) iarray ]
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    }
  [@@deriving sexp_of]

  let reference =
    { width = 768
    ; depth = 128
    ; vocabulary = 50_304
    ; layers = 12
    ; attention_layers = `All
    ; fused = true
    ; bf16 = true
    ; online_loss = true
    }
  ;;

  let tiny =
    { width = 16
    ; depth = 8
    ; vocabulary = 32
    ; layers = 2
    ; attention_layers = `All
    ; fused = false
    ; bf16 = false
    ; online_loss = false
    }
  ;;

  (* ANVIL2 removes block 7 of the original twelve. Its attention blocks 0, 1, 2, 3, 5, 8
     and 10 become the following compact indices. *)
  let seven t =
    { t with
      layers = 11
    ; attention_layers = `At (Iarray.map [: 0; 1; 2; 3; 5; 7; 9 :] ~f:(fun i -> i, `Wide))
    }
  ;;

  let mixed t =
    { t with
      layers = 11
    ; attention_layers =
        `At
          [: 0, `Narrow
           ; 1, `Narrow
           ; 2, `Narrow
           ; 3, `Wide
           ; 5, `Narrow
           ; 7, `Narrow
           ; 9, `Wide
          :]
    }
  ;;

  let attention_count t =
    match t.attention_layers with
    | `All -> t.layers
    | `At indices -> Iarray.length indices
  ;;

  let narrow_count t =
    match t.attention_layers with
    | `All -> 0
    | `At indices ->
      Iarray.count indices ~f:(function
        | _, `Narrow -> true
        | _, `Wide -> false)
  ;;

  let wide_count t = attention_count t - narrow_count t

  let validate
    ({ width; depth; vocabulary; layers; attention_layers; fused; bf16; online_loss } as t)
    =
    if depth < 8
       || depth % 4 <> 0
       || width <= 0
       || width > Int.max_value / 4
       || width % depth <> 0
       || vocabulary <= 0
       || layers <= 0
       || layers > Int.max_value / 4
       || ((fused || online_loss) && not bf16)
    then raise_s [%message "Invalid speedrun architecture" (t : t)];
    match attention_layers with
    | `All -> ()
    | `At indices ->
      if wide_count t = 0
      then invalid_arg "Expected at least one full-width attention layer";
      Iarray.iteri indices ~f:(fun i (layer, _) ->
        if layer < 0 || layer >= layers || (i > 0 && layer <= fst indices.:(i - 1))
        then raise_s [%message "Invalid attention layer order" (t : t)])
  ;;

  (* Physical attention slots are dense. A feed-forward-only block uses neither a
     projection nor a normalization gain for attention. *)
  let schedule t =
    let slots = Array.create ~len:t.layers None in
    (match t.attention_layers with
     | `All -> Array.iteri slots ~f:(fun i _ -> slots.(i) <- Some (`Wide i))
     | `At indices ->
       let wide, narrow =
         Iarray.partition_map indices ~f:(function
           | layer, `Wide -> First layer
           | layer, `Narrow -> Second layer)
       in
       Iarray.iteri wide ~f:(fun slot i -> slots.(i) <- Some (`Wide slot));
       Iarray.iteri narrow ~f:(fun slot i -> slots.(i) <- Some (`Narrow slot)));
    List.concat_mapi (Array.to_list slots) ~f:(fun layer -> function
      | Some slot -> [ slot; `Mlp layer ]
      | None -> [ `Mlp layer ])
  ;;
end

module Matrices = struct
  module Narrow = struct
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; channels; width ]]
      ; project : Value.t [@shape [ narrow_layers; width; channels ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; up : Value.t [@shape [ layers; 4 * width; width ]]
    ; down : Value.t [@shape [ layers; width; 4 * width ]]
    }
  [@@deriving fox]
end

module Bias = struct
  module Narrow = struct
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; channels ]]
      ; project : Value.t [@shape [ narrow_layers; width ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; up : Value.t [@shape [ layers; 4 * width ]]
    ; down : Value.t [@shape [ layers; width ]]
    ; head : Value.t [@shape [ vocabulary ]]
    }
  [@@deriving fox]
end

module Auxiliary = struct
  type t =
    { embedding : Value.t [@shape [ vocabulary; width ]]
    ; head : Value.t [@shape [ vocabulary; width ]]
    ; gains : Value.t [@shape [ norms; width ]]
    ; bias : (Bias.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Bias))])
    }
  [@@deriving fox]
end

type t =
  { matrices : Matrices.t
  ; auxiliary : Auxiliary.t
  }
[@@deriving fox]

let fill dims x = Tensor.Typed.F32.create ~dims (F32.unbox x) |> Value.of_typed_tensor

let create ~(config : Config.t) ~seed ~bias =
  Config.validate config;
  let { Config.width
      ; depth = _
      ; vocabulary
      ; layers
      ; attention_layers = _
      ; fused = _
      ; bf16 = _
      ; online_loss = _
      }
    =
    config
  in
  let attention_layers = Config.wide_count config in
  let narrow_layers = Config.narrow_count config in
  let channels = width / 2 in
  let key = Fox_random.key seed in
  let sample ~std ~dims stream =
    Fox_random.normal ~type_:Float32 ~std ~dims (Fox_random.fold_in key stream)
  in
  let std = Float.sqrt (0.33 /. Float.of_int width) in
  let attention =
    let qkv = sample ~std ~dims:[: 3 * attention_layers; width; width :] 1 in
    let out = fill [: attention_layers; width; width :] 0.s in
    eval ~f:(fun () -> Value.concat [ qkv; out ] ~dim:0)
  in
  let narrow =
    if narrow_layers = 0
    then None
    else
      Some
        { Matrices.Narrow.qkv =
            sample ~std ~dims:[: 3 * narrow_layers; channels; width :] 4
        ; project = fill [: narrow_layers; width; channels :] 0.s
        }
  in
  let up = sample ~std ~dims:[: layers; 4 * width; width :] 2 in
  let down = fill [: layers; width; 4 * width :] 0.s in
  let embedding = sample ~std:1. ~dims:[: vocabulary; width :] 3 in
  let head = fill [: vocabulary; width :] 0.s in
  let gains = fill [: layers + attention_layers + narrow_layers + 2; width :] 1.s in
  let bias =
    match bias with
    | false -> None
    | true ->
      Some
        { Bias.attention = fill [: 4 * attention_layers; width :] 0.s
        ; narrow =
            Option.map narrow ~f:(fun _ ->
              { Bias.Narrow.qkv = fill [: 3 * narrow_layers; channels :] 0.s
              ; project = fill [: narrow_layers; width :] 0.s
              })
        ; up = fill [: layers; 4 * width :] 0.s
        ; down = fill [: layers; width :] 0.s
        ; head = fill [: vocabulary :] 0.s
        }
  in
  { matrices = { attention; narrow; up; down }
  ; auxiliary = { embedding; head; gains; bias }
  }
;;

(* Frequencies are negative for clockwise rotations. The remaining pairs carry content
   without any position dependence. *)
let positions ~time ~depth ~narrow =
  let frequencies =
    Iarray.init (depth / 2) ~f:(fun i ->
      let count = if narrow then depth / 2 else depth / 4 in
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
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ outputs; inputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let round = round_activation ~bf16 [@fox] in
  let weight = Value.transpose (round weight) in
  let bias = Option.map bias ~f:round in
  (Fox_nn.linear ~precision:`Highest () [@fox]) ?bias ~weight (round x)
;;

let%fox attention
  ~(narrow : (bool[@static]))
  ~(config : (Config.t[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
  ~(project : (Value.t[@shape [ width; channels ]]))
  (position : Fox_nn.Rotary.t)
  (qkv : (Value.t[@shape [ batch; time; 3 * channels ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let { Config.depth
      ; width
      ; layers = _
      ; attention_layers = _
      ; vocabulary = _
      ; fused
      ; bf16
      ; online_loss = _
      }
    =
    config
  in
  let heads = width / depth in
  let channels = (Value.dims project).:(1) in
  let depth = if narrow then depth / 2 else depth in
  let scale = if narrow then 0.13 else 0.12 in
  let dims = Value.dims qkv in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let split i =
    Value.slice qkv ~dim:2 ~start:(i * channels) ~stop:((i + 1) * channels)
    |> Value.reshape ~dims:[: batch; time; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  let normalize x =
    let weight = fill [: depth :] 1.s in
    (Fox_nn.rms_norm ~eps:0x1p-23 () [@fox]) ~weight (Value.cast x Float32)
    |> (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) position
  in
  let query =
    normalize (split 0)
    |> fun q -> Value.scale q (scale *. Float.sqrt (Float.of_int depth))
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
  Value.reshape y ~dims:[: batch; time; channels :]
  |> (linear ~bf16 [@fox]) ?bias ~weight:project
;;

let%fox features
  ~(config : (Config.t[@static]))
  ({ matrices = { attention = projections; narrow; up; down }
   ; auxiliary = { embedding; head = _; gains; bias }
   } :
    t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  Config.validate config;
  let { Config.width
      ; depth
      ; vocabulary = _
      ; layers = _
      ; attention_layers = _
      ; fused = _
      ; bf16
      ; online_loss = _
      }
    =
    config
  in
  let attention_layers = Config.wide_count config in
  let schedule = Config.schedule config in
  let time = (Value.dims ids).:(1) in
  let narrow_positions =
    Option.map narrow ~f:(fun _ -> positions ~time ~depth:(depth / 2) ~narrow:true)
  in
  let positions = positions ~time ~depth ~narrow:false in
  let linear = linear ~bf16 [@fox] in
  let round = round_activation ~bf16 [@fox] in
  let slice ?(length = 1) x ~start ~dims =
    Value.slice x ~dim:0 ~start ~stop:(start + length) |> Value.reshape ~dims
  in
  let norm i x =
    let gain = slice gains ~start:i ~dims:[: width :] in
    if config.fused
    then (Fox_nn.fused_rms_norm ~eps:0x1p-23 () [@fox]) ~weight:gain x
    else
      (Fox_nn.rms_norm ~eps:0x1p-23 () [@fox]) ~weight:gain (Value.cast x Float32)
      |> round
  in
  let attend i x =
    let qkv = slice projections ~start:(3 * i) ~length:3 ~dims:[: 3 * width; width :] in
    let output = (3 * attention_layers) + i in
    let project = slice projections ~start:output ~dims:[: width; width :] in
    let qkv_bias =
      Option.map bias ~f:(fun b ->
        slice b.attention ~start:(3 * i) ~length:3 ~dims:[: 3 * width :])
    in
    let project_bias =
      Option.map bias ~f:(fun b -> slice b.attention ~start:output ~dims:[: width :])
    in
    linear ?bias:qkv_bias ~weight:qkv x
    |> (attention ~config ~narrow:false [@fox]) ?bias:project_bias ~project positions
  in
  let attend_narrow i x =
    let { Matrices.Narrow.qkv; project } = Option.value_exn narrow in
    let positions = Option.value_exn narrow_positions in
    let channels = width / 2 in
    let qkv = slice qkv ~start:(3 * i) ~length:3 ~dims:[: 3 * channels; width :] in
    let project = slice project ~start:i ~dims:[: width; channels :] in
    let bias = Option.map bias ~f:(fun b -> Option.value_exn b.narrow) in
    let qkv_bias =
      Option.map bias ~f:(fun b ->
        slice b.qkv ~start:(3 * i) ~length:3 ~dims:[: 3 * channels :])
    in
    let project_bias =
      Option.map bias ~f:(fun b -> slice b.project ~start:i ~dims:[: width :])
    in
    linear ?bias:qkv_bias ~weight:qkv x
    |> (attention ~config ~narrow:true [@fox]) ?bias:project_bias ~project positions
  in
  let mlp i x =
    let expand = slice up ~start:i ~dims:[: 4 * width; width :] in
    let contract = slice down ~start:i ~dims:[: width; 4 * width :] in
    let up_bias =
      Option.map bias ~f:(fun b -> slice b.up ~start:i ~dims:[: 4 * width :])
    in
    let down_bias =
      Option.map bias ~f:(fun b -> slice b.down ~start:i ~dims:[: width :])
    in
    let h = linear ?bias:up_bias ~weight:expand x |> (Fox_nn.relu [@fox]) in
    linear ?bias:down_bias ~weight:contract (Value.mul h h)
  in
  let initial = (Fox_nn.embedding [@fox]) ~weight:embedding ids |> norm 0 in
  List.foldi schedule ~init:initial ~f:(fun i x stage ->
    let normalized = norm (i + 1) x in
    let delta =
      match stage with
      | `Wide slot -> attend slot normalized
      | `Narrow slot -> attend_narrow slot normalized
      | `Mlp layer -> mlp layer normalized
    in
    Value.add x delta)
  |> norm (List.length schedule + 1)
;;

let%fox cap (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape [ batch; time; classes ]])
  =
  let denominator x =
    let base = Value.scalar_like x 225. |> Value.broadcast ~dims:(Value.dims x) in
    Value.sqrt (Value.add base (Value.mul x x))
  in
  (* For f(x) = 15x / sqrt(225 + x²), f'(x) = (15 / sqrt(225 + x²))³. This gives a single
     path from each output cotangent to its logit. The quotient rule otherwise builds two
     terms over the whole vocabulary. *)
  Fox_effect.Private.custom_jvp
    (Value.cast logits Float32)
    ~primal:(fun x -> Value.div (Value.scale x 15.) (denominator x))
    ~tangent:(fun ~input ~primal:_ dx ->
      let limit =
        Value.scalar_like input 15. |> Value.broadcast ~dims:(Value.dims input)
      in
      let scale = Value.div limit (denominator input) in
      Value.mul (Value.mul (Value.mul scale scale) scale) dx)
;;

let%expect_test "the slope of the smooth bound falls symmetrically away from zero" =
  let%fox objective (x : (Value.t[@shape [ batch; time; classes ]]))
    : (Value.t[@shape []])
    =
    Value.sum ((cap [@fox]) x)
  in
  let input =
    Tensor.of_list Float32 [ -20.s; 0.s; 20.s ]
    |> Tensor.reshape ~dims:[: 1; 1; 3 :]
    |> Value.of_tensor
  in
  let show x =
    let t = Value.to_tensor_exn x in
    List.init 3 ~f:(fun i ->
      Tensor.get_exn Float32 t [: 0; 0; i :]
      |> Float32.to_float
      |> Float.round_significant ~significant_digits:4)
    |> [%sexp_of: float list]
    |> print_s
  in
  show (Fox.jit ~result:`Host cap input);
  [%expect {| (-12 0 12) |}];
  show (Fox.jit ~result:`Host (Fox.grad objective) input);
  [%expect {| (0.216 1 0.216) |}]
;;

let%fox sampled_logits
  ~(config : (Config.t[@static]))
  ~(classes : (Value.t[@shape [ selected ]]))
  (params : t)
  (inputs : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; selected ]])
  =
  let x = (features ~config [@fox]) params inputs in
  let select rows = Value.gather rows ~dim:0 ~indices:classes in
  let bias = Option.map params.auxiliary.bias ~f:(fun b -> select b.head) in
  let weight = select params.auxiliary.head in
  (linear ~bf16:config.bf16 [@fox]) ?bias ~weight x
;;

let%fox raw_logits
  ~(config : (Config.t[@static]))
  (params : t)
  (inputs : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let x = (features ~config [@fox]) params inputs in
  let bias = Option.map params.auxiliary.bias ~f:(fun b -> b.head) in
  (linear ~bf16:config.bf16 [@fox]) ?bias ~weight:params.auxiliary.head x
;;

let%fox forward
  ~(config : (Config.t[@static]))
  (params : t)
  (inputs : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  (raw_logits ~config [@fox]) params inputs |> (cap [@fox])
;;

let%fox loss
  ~(config : (Config.t[@static]))
  ?(classes : (Value.t[@shape [ selected ]]) option)
  ?(prediction : (Value.t[@shape [ 3 ]]) option)
  (params : t)
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape []])
  =
  let raw =
    match classes with
    | None -> (raw_logits ~config [@fox]) params inputs
    | Some classes -> (sampled_logits ~config [@fox]) ~classes params inputs
  in
  let logits =
    match config.online_loss with
    | true -> raw
    | false -> (cap [@fox]) raw
  in
  match prediction with
  | None ->
    (match config.online_loss with
     | true ->
       (Fox_loss.Sparse.online_cross_entropy ~soft_cap:15. () [@fox]) ~targets logits
     | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits)
  | Some schedule ->
    let ~labels, ~weights = (Prediction.align [@fox]) ~inputs ~targets ~schedule in
    let soft_cap = Option.some_if config.online_loss 15. in
    (Fox_loss.Sparse.weighted_cross_entropy
       ~online:config.online_loss
       ?soft_cap
       () [@fox])
      ~targets:labels
      ~weights
      logits
;;
