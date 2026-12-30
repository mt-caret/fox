open! Core
open! Ox
open! Fox_core

module Config = struct
  type fp8 =
    | Disabled
    | Straight_through
    | Round_gradients of { scale : float }
  [@@deriving sexp_of]

  type t =
    { width : int
    ; depth : int
    ; vocabulary : int
    ; layers : int
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    ; fp8_head : fp8
    ; fp8_mlp : fp8
    ; saturated_down_gradient : [ `Zero | `Straight_through ]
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
    ; fp8_head = Disabled
    ; fp8_mlp = Disabled
    ; saturated_down_gradient = `Zero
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
    ; fp8_head = Disabled
    ; fp8_mlp = Disabled
    ; saturated_down_gradient = `Zero
    }
  ;;

  let enabled = function
    | Disabled -> false
    | Straight_through | Round_gradients _ -> true
  ;;

  let validate
    ({ width
     ; depth
     ; vocabulary
     ; layers
     ; fused
     ; bf16
     ; online_loss
     ; fp8_head
     ; fp8_mlp
     ; saturated_down_gradient = _
     } as t)
    =
    if depth < 8
       || depth % 4 <> 0
       || width <= 0
       || width > Int.max_value / 4
       || width % depth <> 0
       || vocabulary <= 0
       || layers <= 0
       || layers > Int.max_value / 4
       || ((fused || online_loss || enabled fp8_head || enabled fp8_mlp) && not bf16)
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

module Bias = struct
  type t =
    { attention : Value.t [@shape [ 4 * layers; width ]]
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
      ; fused = _
      ; bf16 = _
      ; online_loss = _
      ; fp8_head = _
      ; fp8_mlp = _
      ; saturated_down_gradient = _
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
  let bias =
    match bias with
    | false -> None
    | true ->
      Some
        { Bias.attention = fill [: 4 * layers; width :] 0.s
        ; up = fill [: layers; 4 * width :] 0.s
        ; down = fill [: layers; width :] 0.s
        ; head = fill [: vocabulary :] 0.s
        }
  in
  { matrices = { attention; up; down }; auxiliary = { embedding; head; gains; bias } }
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
  ?(fp8 : (Config.fp8[@static]) = Disabled)
  ?(input_scale : (float[@static]) = 8.)
  ?(saturated_input_gradient : ([ `Straight_through | `Zero ][@static]) =
    `Straight_through)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ outputs; inputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let round = round_activation ~bf16 [@fox] in
  let weight = Value.transpose (round weight) in
  let bias = Option.map bias ~f:round in
  let layer =
    match fp8 with
    | Disabled -> Fox_nn.linear ~precision:`Highest ()
    | Straight_through ->
      Fox_nn.fp8_linear ~input_scale ~weight_scale:512. ~saturated_input_gradient ()
    | Round_gradients { scale } ->
      Fox_nn.fp8_linear
        ~input_scale
        ~weight_scale:512.
        ~saturated_input_gradient
        ~gradient_scale:scale
        ()
  in
  (layer [@fox]) ?bias ~weight (round x)
;;

(* The contraction rounds squared ReLU outputs to E4M3FN. At a multiplier of two, a
   preactivation of 100 already gives the same input as 15. Continuing to differentiate
   its unbounded square would amplify the incoming gradient. *)
let%fox contraction
  ~(config : (Config.t[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
  ~(weight : (Value.t[@shape [ width; 4 * width ]]))
  (h : (Value.t[@shape [ batch; time; 4 * width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  (linear
     ~bf16:config.bf16
     ~fp8:config.fp8_mlp
     ~input_scale:2.
     ~saturated_input_gradient:config.saturated_down_gradient
     () [@fox])
    ?bias
    ~weight
    (Value.mul h h)
;;

let%expect_test "only saturated squares stop propagating into the expansion" =
  let config =
    { Config.tiny with bf16 = true; fp8_mlp = Round_gradients { scale = 64. } }
  in
  let x = Tensor.of_list Float32 [ 1.s; 10.s; 15.s; 100.s ] |> Value.of_tensor in
  let run config =
    let%fox objective (x : (Value.t[@shape [ 4 ]])) : (Value.t[@shape []]) =
      let h = Value.cast x Bfloat16 |> Value.reshape ~dims:[: 1; 1; 4 :] in
      let weight = fill [: 1; 4 :] 0.5s in
      let y = (contraction ~config [@fox]) ?bias:None ~weight h in
      Value.sum (Value.cast y Float32)
    in
    let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) x in
    let tensor = Value.to_tensor_exn in
    print_s
      [%message
        "" ~value:(tensor value : Tensor.t) ~gradient:(tensor gradient : Tensor.t)]
  in
  run config;
  [%expect {| ((value 272) (gradient (1 10 0 0))) |}];
  run { config with saturated_down_gradient = `Straight_through };
  [%expect {| ((value 272) (gradient (1 10 15 100))) |}]
;;

let%fox attention
  ~(config : (Config.t[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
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
      ; fp8_head = _
      ; fp8_mlp = _
      ; saturated_down_gradient = _
      }
    =
    config
  in
  let heads = width / depth in
  let dims = Value.dims qkv in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let query_scale = 0.12 *. Float.sqrt (Float.of_int depth) in
  let eps = 0x1p-23 in
  let round = round_activation ~bf16 [@fox] in
  let unpack () =
    let split i =
      Value.slice qkv ~dim:2 ~start:(i * width) ~stop:((i + 1) * width)
      |> Value.reshape ~dims:[: batch; time; heads; depth :]
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    in
    let normalize x =
      let weight = fill [: depth :] 1.s in
      (Fox_nn.rms_norm ~eps () [@fox]) ~weight (Value.cast x Float32)
      |> (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) position
    in
    ( ~query:(Value.scale (normalize (split 0)) query_scale)
    , ~key:(normalize (split 1))
    , ~value:(split 2) )
  in
  let y =
    match fused with
    | true ->
      let packed =
        if Int.is_pow2 depth && depth <= 256
        then
          Value.reshape qkv ~dims:[: batch; time; 3; heads; depth :]
          |> (Fox_nn.Rotary.fused_qkv ~eps ~query_scale position [@fox])
        else (
          let ~query, ~key, ~value = unpack () in
          let pack x =
            round x
            |> Value.permute ~axes:[: 0; 2; 1; 3 :]
            |> Value.reshape ~dims:[: batch; time; 1; heads; depth :]
          in
          Value.concat [ pack query; pack key; pack value ] ~dim:2)
      in
      (Fox_nn.fused_causal_attention ~dropout:0. [@fox]) packed
    | false ->
      let ~query, ~key, ~value = unpack () in
      (Fox_nn.scaled_dot_product_attention ~causal:true ~precision:`Highest () [@fox])
        ~query
        ~key
        ~value:(Value.cast value Float32)
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
      |> round
  in
  Value.reshape y ~dims:[: batch; time; width :]
  |> (linear ~bf16 () [@fox]) ?bias ~weight:project
;;

(* Only the training loop sees these statistics. They are auxiliary outputs of
   differentiation and never contribute to the parameter gradients. *)
let%fox post_peak (x : (Value.t[@shape [ batch; time; expansion ]]))
  : (Value.t[@shape []])
  =
  Fox_effect.Private.custom_jvp
    ~primal:(fun x -> Value.cast (Value.max x) Float32)
    ~tangent:(fun ~input:_ ~primal _ -> Value.scalar_like primal 0.)
    x
;;

let%fox lagged_contraction
  ~(fp8 : (Config.fp8[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
  ~(weight : (Value.t[@shape [ width; expansion ]]))
  ~(input_step : (Value.t[@shape []]))
  (x : (Value.t[@shape [ batch; time; expansion ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let gradient_scale =
    match fp8 with
    | Disabled -> invalid_arg "Lagged scaling requires FP8 contractions"
    | Straight_through -> None
    | Round_gradients { scale } -> Some scale
  in
  let weight = Value.transpose (Value.cast weight Bfloat16) in
  let bias = Option.map bias ~f:(fun b -> Value.cast b Bfloat16) in
  (Fox_nn.fp8_linear_step ~weight_scale:512. ?gradient_scale () [@fox])
    ~input_step
    ?bias
    ~weight
    x
;;

let%fox features_and_peaks
  ~(config : (Config.t[@static]))
  ?(post_steps : (Value.t[@shape [ layers ]]) option)
  ({ matrices = { attention = projections; up; down }
   ; auxiliary = { embedding; head = _; gains; bias }
   } :
    t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : hidden:(Value.t[@shape [ batch; time; width ]]) * peaks:(Value.t[@shape [ layers ]])
  =
  Config.validate config;
  let { Config.width
      ; depth
      ; vocabulary = _
      ; layers
      ; fused = _
      ; bf16
      ; online_loss = _
      ; fp8_head = _
      ; fp8_mlp
      ; saturated_down_gradient = _
      }
    =
    config
  in
  let time = (Value.dims ids).:(1) in
  let positions = positions ~time ~depth in
  let expand_layer = linear ~bf16 ~fp8:fp8_mlp () in
  let linear = linear ~bf16 () [@fox] in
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
  let block i x =
    let qkv = slice projections ~start:(3 * i) ~length:3 ~dims:[: 3 * width; width :] in
    let project = slice projections ~start:((3 * layers) + i) ~dims:[: width; width :] in
    let expand = slice up ~start:i ~dims:[: 4 * width; width :] in
    let contract = slice down ~start:i ~dims:[: width; 4 * width :] in
    let qkv_bias =
      Option.map bias ~f:(fun b ->
        slice b.attention ~start:(3 * i) ~length:3 ~dims:[: 3 * width :])
    in
    let project_bias =
      Option.map bias ~f:(fun b ->
        slice b.attention ~start:((3 * layers) + i) ~dims:[: width :])
    in
    let up_bias =
      Option.map bias ~f:(fun b -> slice b.up ~start:i ~dims:[: 4 * width :])
    in
    let down_bias =
      Option.map bias ~f:(fun b -> slice b.down ~start:i ~dims:[: width :])
    in
    let attended =
      norm ((2 * i) + 1) x
      |> linear ?bias:qkv_bias ~weight:qkv
      |> (attention ~config [@fox]) ?bias:project_bias ~project positions
    in
    let x = Value.add x attended in
    let h =
      norm ((2 * i) + 2) x
      |> (expand_layer [@fox]) ?bias:up_bias ~weight:expand
      |> (Fox_nn.relu [@fox])
    in
    match post_steps with
    | None ->
      let delta = (contraction ~config [@fox]) ?bias:down_bias ~weight:contract h in
      ~hidden:(Value.add x delta), ~peak:None
    | Some steps ->
      let input_step = slice steps ~start:i ~dims:[::] in
      let squared = Value.mul h h in
      let delta =
        (lagged_contraction ~fp8:fp8_mlp [@fox])
          ?bias:down_bias
          ~weight:contract
          ~input_step
          squared
      in
      let peak = (post_peak [@fox]) squared |> Value.reshape ~dims:[: 1 :] in
      ~hidden:(Value.add x delta), ~peak:(Some peak)
  in
  let initial = (Fox_nn.embedding [@fox]) ~weight:embedding ids |> norm 0 in
  let hidden, peaks =
    List.fold (List.range 0 layers) ~init:(initial, []) ~f:(fun (x, peaks) i ->
      let ~hidden, ~peak = block i x in
      hidden, Option.fold peak ~init:peaks ~f:(fun peaks peak -> peak :: peaks))
  in
  let peaks =
    match List.rev peaks with
    | [] -> fill [: layers :] 0.s
    | p :: ps -> Value.concat (p :: ps) ~dim:0
  in
  ~hidden:(norm ((2 * layers) + 1) hidden), ~peaks
;;

let%fox features
  ~(config : (Config.t[@static]))
  (params : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let ~hidden, ~peaks:_ = (features_and_peaks ~config [@fox]) params ids in
  hidden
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

let%fox project
  ~(config : (Config.t[@static]))
  (params : t)
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let bias = Option.map params.auxiliary.bias ~f:(fun b -> b.head) in
  (linear ~bf16:config.bf16 ~fp8:config.fp8_head () [@fox])
    ?bias
    ~weight:params.auxiliary.head
    x
  |> (cap [@fox])
;;

let%fox forward
  ~(config : (Config.t[@static]))
  (params : t)
  (inputs : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let x = (features ~config [@fox]) params inputs in
  (project ~config [@fox]) params x
;;

let%fox loss_and_peaks
  ~(config : (Config.t[@static]))
  ?(post_steps : (Value.t[@shape [ layers ]]) option)
  (params : t)
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  : loss:(Value.t[@shape []]) * peaks:(Value.t[@shape [ layers ]])
  =
  let ~hidden, ~peaks = (features_and_peaks ~config [@fox]) ?post_steps params inputs in
  let logits = (project ~config [@fox]) params hidden in
  let loss =
    match config.online_loss with
    | true ->
      (Fox_loss.Sparse.online_cross_entropy () [@fox])
        ~targets
        (Value.cast logits Bfloat16)
    | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
  in
  ~loss, ~peaks
;;

let%fox loss
  ~(config : (Config.t[@static]))
  (params : t)
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape []])
  =
  let ~loss, ~peaks:_ = (loss_and_peaks ~config [@fox]) params ~inputs ~targets in
  loss
;;
