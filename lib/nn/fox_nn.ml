open! Core
open! Ox_kernel
open! Fox_core
module Moe = Moe

let affine x param ~f =
  match param with
  | None -> x
  | Some p -> f x (Value.broadcast p ~dims:(Value.dims x))
;;

let%fox linear
  ?(out_type : (Type.Packed.t option[@static]))
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  let dims = Value.dims x in
  let rank = Iarray.length dims in
  let y =
    if rank <= 2
    then Value.matmul ?out_type ~precision x weight
    else (
      (* A shared matrix needs one product for all rows. Count rows explicitly because an
         inferred dimension would be ambiguous at zero input width. *)
      let prefix = Iarray.subo dims ~len:(rank - 1) in
      let rows = Iarray.fold prefix ~init:1 ~f:( * ) in
      let inputs = Iarray.last_exn dims in
      let outputs = Iarray.last_exn (Value.dims weight) in
      let flat = Value.reshape x ~dims:[: rows; inputs :] in
      Value.matmul ?out_type ~precision flat weight
      |> Value.reshape ~dims:(Iarray.append prefix [: outputs :]))
  in
  affine y bias ~f:Value.add
;;

let valid_fp8_scale scale =
  let valid x =
    let x = Float32.of_float x in
    Float32.is_finite x && Float32.(x > 0.s)
  in
  valid scale && valid (1. /. scale)
;;

let check_fp8_scale ~name scale =
  if not (valid_fp8_scale scale)
  then
    invalid_arg
      (sprintf
         "Fox_nn.fp8_linear: %s and its reciprocal must be positive finite Float32 values"
         name)
;;

let%fox scaled_fp8
  ~(format : ([ `E4m3fn | `E5m2 ][@static]))
  ~(factor : (float[@static]))
  (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let round =
    match format with
    | `E4m3fn -> Value.round_e4m3fn
    | `E5m2 -> Value.round_e5m2
  in
  (* XLA folds the inverse scaling into the product when the Bfloat16 cast follows
     scaling, with no intermediate cast after rounding. *)
  let rounded = round (Value.scale (Value.cast x Float32) factor) in
  Value.cast (Value.scale rounded (1. /. factor)) Bfloat16
;;

let%fox current_e4m3fn (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  let x = Value.cast x Float32 in
  let scalar = Value.scalar_like x in
  let expand y = Value.broadcast y ~dims:(Value.dims x) in
  let peak = Value.max (Value.maximum x (Value.neg x)) in
  (* A normal lower bound keeps both the step and its reciprocal finite even for
     zero-initialized projections. Preserve NaNs locally by falling back to unit scaling
     when the maximum isn't finite. *)
  let step =
    Value.select
      ~mask:(Value.lt peak (scalar Float.infinity))
      ~on_true:(Value.maximum (Value.div peak (scalar 448.)) (scalar 0x1p-120))
      ~on_false:(scalar 1.)
  in
  let factor = Value.div (scalar 1.) step in
  let rounded = Value.round_e4m3fn (Value.mul x (expand factor)) in
  Value.cast (Value.mul rounded (expand step)) Bfloat16
;;

let%fox fp8_operand
  ~(saturated_gradient : ([ `Straight_through | `Zero ][@static]))
  ~(scale : (float option[@static]))
  (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  if not (Type.Packed.equal (Value.type_ x) (T Bfloat16))
  then invalid_arg "Fox_nn.fp8_linear: expected Bfloat16 input and weight";
  let tangent ~input ~primal:_ dx =
    match saturated_gradient, scale with
    | `Straight_through, _ | `Zero, None -> dx
    | `Zero, Some factor ->
      (* Compare before rounding. Exactly ±448 still passes the tangent. *)
      let scaled = Value.scale (Value.cast input Float32) factor in
      let magnitude = Value.maximum scaled (Value.neg scaled) in
      let fill x a = Value.broadcast (Value.scalar_like x a) ~dims:(Value.dims x) in
      let saturated = Value.gt magnitude (fill scaled 448.) in
      Value.select ~mask:saturated ~on_true:(fill dx 0.) ~on_false:dx
  in
  Fox_effect.Private.custom_jvp
    x
    ~primal:(fun x ->
      match scale with
      | None -> (current_e4m3fn [@fox]) x
      | Some factor -> (scaled_fp8 ~format:`E4m3fn ~factor [@fox]) x)
    ~tangent
;;

(* The approximation belongs to the backward computation only. Rounding the incoming
   cotangent is nonlinear, so it cannot be transposed from a JVP. The identity saves no
   residual tensors. *)
let with_rounded_gradient ~format ~factor =
  let%fox identity (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) = x in
  let%fox reject
    ~input:(_input : (Value.t[@shape dims]))
    ~primal:(_primal : (Value.t[@shape dims]))
    ~tangent:(_tangent : (Value.t[@shape dims]))
    : (Value.t[@shape dims])
    =
    invalid_arg
      "Fox_nn.fp8_linear: gradient_scale supports only first-order reverse mode. Omit \
       gradient_scale for forward or higher derivatives."
  in
  let first_order f = Fox.custom_jvp f ~tangent:reject in
  let%fox forward (x : (Value.t[@shape dims]))
    : value:(Value.t[@shape dims]) * residuals:unit
    =
    let value = (first_order identity [@fox]) x in
    ~value, ~residuals:()
  in
  let%fox backward ~(residuals : unit) ~(cotangents : (Value.t[@shape dims]))
    : (Value.t[@shape dims])
    =
    let () = residuals in
    (first_order (scaled_fp8 ~format ~factor) [@fox]) cotangents
  in
  Fox.custom_vjp identity ~residuals:Fox.Spec.unit ~forward ~backward
;;

let%fox round_pullback
  ~(gradient_scale : (float option[@static]))
  ~(gradient_format : ([ `E4m3fn | `E5m2 ] option[@static]))
  (y : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  match gradient_scale, gradient_format with
  | None, None -> y
  | None, Some _ ->
    invalid_arg "Fox_nn.fp8_linear: gradient_format requires gradient_scale"
  | Some scale, format ->
    let format = Option.value format ~default:`E4m3fn in
    check_fp8_scale ~name:"gradient_scale" scale;
    (with_rounded_gradient ~format ~factor:scale [@fox]) y
;;

let%fox project_fp8
  ?(weight_scale : (float option[@static]))
  ?(gradient_scale : (float option[@static]))
  ?(gradient_format : ([ `E4m3fn | `E5m2 ] option[@static]))
  ?(precision : (Matmul_precision.t[@static]) = `Highest)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  Option.iter weight_scale ~f:(check_fp8_scale ~name:"weight_scale");
  let weight =
    (fp8_operand ~scale:weight_scale ~saturated_gradient:`Straight_through [@fox]) weight
  in
  let y = (linear ~precision () [@fox]) ?bias:None ~weight x in
  let y = (round_pullback ~gradient_scale ~gradient_format [@fox]) y in
  (* Keep the bias outside the rounded pullback. *)
  affine y bias ~f:Value.add
;;

let%fox fp8_linear
  ?(input_scale : (float option[@static]))
  ?(weight_scale : (float option[@static]))
  ?(gradient_scale : (float option[@static]))
  ?(gradient_format : ([ `E4m3fn | `E5m2 ] option[@static]))
  ?(saturated_input_gradient : ([ `Straight_through | `Zero ][@static]) =
    `Straight_through)
  ?(precision : (Matmul_precision.t[@static]) = `Highest)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  Option.iter input_scale ~f:(check_fp8_scale ~name:"input_scale");
  let x =
    (fp8_operand ~scale:input_scale ~saturated_gradient:saturated_input_gradient [@fox]) x
  in
  (project_fp8 ?weight_scale ?gradient_scale ?gradient_format ~precision () [@fox])
    ?bias
    ~weight
    x
;;

let%fox fp8_batched_linear
  ?(input_scale : (float option[@static]))
  ?(weight_scale : (float option[@static]))
  ?(gradient_scale : (float option[@static]))
  ?(saturated_input_gradient : ([ `Straight_through | `Zero ][@static]) =
    `Straight_through)
  ?(precision : (Matmul_precision.t[@static]) = `Highest)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ groups; outputs ]]) option)
  ~(weight : (Value.t[@shape [ groups; inputs; outputs ]]))
  (x : (Value.t[@shape [ groups; rows; inputs ]]))
  : (Value.t[@shape [ groups; rows; outputs ]])
  =
  Option.iter input_scale ~f:(check_fp8_scale ~name:"input_scale");
  Option.iter weight_scale ~f:(check_fp8_scale ~name:"weight_scale");
  let x =
    (fp8_operand ~scale:input_scale ~saturated_gradient:saturated_input_gradient [@fox]) x
  in
  let weight =
    (fp8_operand ~scale:weight_scale ~saturated_gradient:`Straight_through [@fox]) weight
  in
  let y =
    Value.matmul ~precision x weight
    |> (round_pullback ~gradient_scale ~gradient_format:None [@fox])
  in
  let bias =
    Option.map bias ~f:(fun b ->
      let dims = Value.dims b in
      Value.reshape b ~dims:[: dims.:(0); 1; dims.:(1) :])
  in
  affine y bias ~f:Value.add
;;

(* The training state can supply a different step at each update. Keep the step outside
   the differentiated variables and avoid a host check on every call. *)
let%fox safe_step (step : (Value.t[@shape []])) : (Value.t[@shape []]) =
  let primal step =
    let scalar = Value.scalar_like step in
    let positive =
      Value.select ~mask:(Value.gt step (scalar 0.)) ~on_true:step ~on_false:(scalar 1.)
    in
    let finite =
      Value.select
        ~mask:(Value.lt positive (scalar Float.infinity))
        ~on_true:positive
        ~on_false:(scalar 1.)
    in
    (* Both the reciprocal and 448 * step must fit in Float32. *)
    Value.minimum (Value.maximum finite (scalar 0x1p-120)) (scalar 0x1p119)
  in
  let tangent ~input:_ ~primal _ = Value.scalar_like primal 0. in
  Fox_effect.Private.custom_jvp ~primal ~tangent step
;;

let%fox fp8_linear_step
  ?(weight_scale : (float option[@static]))
  ?(gradient_scale : (float option[@static]))
  ?(gradient_format : ([ `E4m3fn | `E5m2 ] option[@static]))
  ?(precision : (Matmul_precision.t[@static]) = `Highest)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(input_step : (Value.t[@shape []]))
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  if not
       (Type.Packed.equal (Value.type_ input_step) (T Float32)
        && Type.Packed.equal (Value.type_ x) (T Bfloat16))
  then invalid_arg "Fox_nn.fp8_linear_step: expected Float32 step and Bfloat16 input";
  let step = (safe_step [@fox]) input_step in
  let x = Value.cast x Float32 in
  let expand y = Value.broadcast y ~dims:(Value.dims x) in
  let factor = Value.div (Value.scalar_like step 1.) step in
  let rounded =
    Fox_effect.Private.custom_jvp
      ~primal:Value.round_e4m3fn
      ~tangent:(fun ~input:_ ~primal:_ dx -> dx)
      (Value.mul x (expand factor))
  in
  let x = Value.cast (Value.mul rounded (expand step)) Bfloat16 in
  (project_fp8 ?weight_scale ?gradient_scale ?gradient_format ~precision () [@fox])
    ?bias
    ~weight
    x
;;

let%fox row_parallel_linear
  ?(out_type : (Type.Packed.t option[@static]))
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  ~(axis : (Mesh.Axis.t[@static]))
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ local_inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ local_inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  let partial = (linear ?out_type ~precision () [@fox]) ~weight x in
  let y = Fox.Parallel.Group.psum ~axis partial in
  affine y bias ~f:Value.add
;;

let%fox embedding
  ~(weight : (Value.t[@shape [ vocabulary; width ]]))
  (ids : (Value.t[@shape prefix]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  Value.gather weight ~dim:0 ~indices:ids
;;

let%fox layer_norm
  ?(eps : (float[@static]) = 1e-5)
  (() : (unit[@static]))
  ?(weight : (Value.t[@shape [ width ]]) option)
  ?(bias : (Value.t[@shape [ width ]]) option)
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  let width = Iarray.last_exn (Value.dims x) in
  if width = 0 then invalid_arg "Fox_nn.layer_norm: expected a nonempty feature axis";
  let eps = Value.scalar_like x eps in
  let rounded = Value.to_float_exn eps in
  if not (Float.is_finite rounded && Float.(rounded > 0.))
  then invalid_arg "Fox_nn.layer_norm: eps must be finite and positive";
  let expand = Value.broadcast ~dims:(Value.dims x) in
  (* Keep the reciprocal visible to the compiler so it can fuse the row reductions. As in
     Value.mean, accumulate Bfloat16 in Float32 and round only the mean. *)
  let reciprocal = 1. /. Float.of_int width in
  let mean v =
    let reduce v =
      Value.scale (Value.sum v ~dims:(`Just [ -1 ]) ~keep_dims:true) reciprocal
    in
    match (Value.shape v).type_ with
    | T Bfloat16 -> Value.cast (reduce (Value.cast v Float32)) Bfloat16
    | T Float32 | T Float | T Int64 | T Bool -> reduce v
  in
  let centered = Value.sub x (expand (mean x)) in
  let variance = mean (Value.mul centered centered) in
  let eps = Value.broadcast eps ~dims:(Value.dims variance) in
  let stdev = Value.sqrt (Value.add variance eps) in
  let normalized = Value.div centered (expand stdev) in
  affine (affine normalized weight ~f:Value.mul) bias ~f:Value.add
;;

let%fox rms_norm
  ?(eps : (float[@static]) = 1e-6)
  (() : (unit[@static]))
  ~(weight : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  let dims = Value.dims x in
  if Iarray.last_exn dims = 0
  then invalid_arg "Fox_nn.rms_norm: expected a nonempty feature axis";
  let normalize x =
    let eps = Value.scalar_like x eps in
    let rounded = Value.to_float_exn eps in
    if not (Float.is_finite rounded && Float.(rounded > 0.))
    then invalid_arg "Fox_nn.rms_norm: eps must be finite and positive";
    let squares = Value.mul x x in
    let mean = Value.mean squares ~dims:(`Just [ -1 ]) ~keep_dims:true in
    let rms = Value.sqrt (Value.add mean (Value.broadcast eps ~dims:(Value.dims mean))) in
    Value.div x (Value.broadcast rms ~dims)
  in
  let normalized =
    match Value.type_ x with
    | T Bfloat16 -> Value.cast (normalize (Value.cast x Float32)) Bfloat16
    | T Float | T Float32 | T Bool | T Int64 -> normalize x
  in
  Value.mul normalized (Value.broadcast weight ~dims)
;;

let%fox fused_layer_norm
  ?(eps : (float[@static]) = 1e-5)
  (() : (unit[@static]))
  ~(weight : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  Primitive.call
    Layer_norm_kernel.forward
    ~static:{ kind = Layer; eps }
    ~operands:[: x; weight :]
;;

let%fox fused_rms_norm
  ?(eps : (float[@static]) = 1e-6)
  (() : (unit[@static]))
  ~(weight : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  Primitive.call
    Layer_norm_kernel.forward
    ~static:{ kind = Rms; eps }
    ~operands:[: x; weight :]
;;

let%fox causal_mask ~(queries : (int[@static])) ~(keys : (int[@static])) (() : unit)
  : (Value.t[@shape [ queries; keys ]])
  =
  (* Capture two vectors instead of a full triangular mask for each layer. *)
  let dims = [: queries; keys :] in
  let limits =
    Value.indices (Iarray.init queries ~f:Int.succ)
    |> Value.reshape ~dims:[: queries; 1 :]
    |> Value.broadcast ~dims
  in
  let columns = Value.indices (Iarray.init keys ~f:Fn.id) |> Value.broadcast ~dims in
  Value.lt columns limits
;;

let%fox attention_softmax (scores : (Value.t[@shape prefix @ [ keys ]]))
  : (Value.t[@shape prefix @ [ keys ]])
  =
  match Value.type_ scores with
  | T Bfloat16 ->
    (* Keep softmax and its derivative in Float32. The value product still sees Bfloat16
       weights and can use the same matrix precision as the query product. *)
    Value.cast (Value.softmax (Value.cast scores Float32) ~dim:(-1)) Bfloat16
  | T Float | T Float32 | T Bool | T Int64 -> Value.softmax scores ~dim:(-1)
;;

module Rotary = Rotary

let%fox attention_weights
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  ?(causal : (bool[@static]) = false)
  ?(window : (int option[@static]))
  (() : (unit[@static]))
  ~(query : (Value.t[@shape batch @ [ queries; depth ]]))
  ~(key : (Value.t[@shape batch @ [ keys; depth ]]))
  : (Value.t[@shape batch @ [ queries; keys ]])
  =
  let dims = Value.dims query in
  let axis = Iarray.length dims - 2 in
  let queries = dims.:(axis) in
  let keys = (Value.dims key).:(axis) in
  let depth = Iarray.last_exn dims in
  if depth = 0 || keys = 0 then invalid_arg "Fox_nn: empty attention depth or keys";
  Option.iter window ~f:(fun length ->
    if length < 1 then invalid_arg "Fox_nn: expected a positive attention window";
    if (not causal) || queries <> keys
    then invalid_arg "Fox_nn: a window requires causal attention with equal lengths");
  let scores = Value.matmul ~precision query (Value.transpose key) in
  let scores = Value.scale scores (1. /. Float.sqrt (Float.of_int depth)) in
  let scores =
    match causal with
    | false -> scores
    | true ->
      let dims = Value.dims scores in
      (* Capture two vectors instead of a full triangular mask for each layer. *)
      let mask_dims = [: queries; keys :] in
      let limits ~offset =
        Value.indices (Iarray.init queries ~f:(fun i -> i + offset))
        |> Value.reshape ~dims:[: queries; 1 :]
        |> Value.broadcast ~dims:mask_dims
      in
      let columns =
        Value.indices (Iarray.init keys ~f:Fn.id) |> Value.broadcast ~dims:mask_dims
      in
      let causal = Value.lt columns (limits ~offset:1) in
      let mask =
        match window with
        | Some w when w < keys ->
          (* j <= i and i - w < j, with zero-based key position j. *)
          let recent = Value.lt (limits ~offset:(-w)) columns in
          Value.select ~mask:causal ~on_true:recent ~on_false:causal
        | Some _ | None -> causal
      in
      let mask = Value.broadcast mask ~dims in
      let on_false =
        Value.broadcast (Value.scalar_like scores Float.neg_infinity) ~dims
      in
      Value.select ~mask ~on_true:scores ~on_false
  in
  (attention_softmax [@fox]) scores
;;

let%fox scaled_dot_product_attention
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  ?(causal : (bool[@static]) = false)
  ?(window : (int option[@static]))
  (() : (unit[@static]))
  ~(query : (Value.t[@shape batch @ [ queries; depth ]]))
  ~(key : (Value.t[@shape batch @ [ keys; depth ]]))
  ~(value : (Value.t[@shape batch @ [ keys; width ]]))
  : (Value.t[@shape batch @ [ queries; width ]])
  =
  Value.matmul
    ~precision
    ((attention_weights ~precision ~causal ?window () [@fox]) ~query ~key)
    value
;;

let%fox grouped_attention
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  (() : (unit[@static]))
  ~(mask : (Value.t[@shape [ batch; queries; keys ]]))
  ~(query : (Value.t[@shape [ batch; queries; q_heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; keys; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; keys; kv_heads; depth ]]))
  : (Value.t[@shape [ batch; queries; q_heads; depth ]])
  =
  if not (Type.Packed.equal (Value.type_ mask) (T Bool))
  then invalid_arg "Fox_nn.grouped_attention: expected a Boolean visibility mask";
  let dims = Value.dims query in
  let batch, queries, heads, depth = dims.:(0), dims.:(1), dims.:(2), dims.:(3) in
  let keys = (Value.dims key).:(1) in
  let kv_heads = (Value.dims key).:(2) in
  let rows = heads / kv_heads * queries in
  (* Fold the extra query heads into the row axis of each product. This keeps a single
     copy of each KV head and sums the contributions in its pullback. *)
  let query =
    Value.permute query ~axes:[: 0; 2; 1; 3 :]
    |> Value.reshape ~dims:[: batch; kv_heads; rows; depth :]
  in
  let key = Value.permute key ~axes:[: 0; 2; 1; 3 :] in
  let value = Value.permute value ~axes:[: 0; 2; 1; 3 :] in
  let scores =
    let scores = Value.matmul ~precision query (Value.transpose key) in
    Value.scale scores (1. /. Float.sqrt (Float.of_int depth))
    |> Value.reshape ~dims:[: batch; heads; queries; keys :]
  in
  let expand x =
    Value.reshape x ~dims:[: batch; 1; queries; Iarray.last_exn (Value.dims x) :]
    |> Value.broadcast ~dims:(Value.dims scores)
  in
  (* An all-masked row would give softmax only negative infinities. Use finite dummy
     scores on that row and discard its probabilities, including in the pullback. *)
  let any =
    Value.max (Value.cast mask Int64) ~dims:(`Just [ -1 ]) ~keep_dims:true
    |> fun x -> Value.cast x Bool
  in
  let fill x = Value.broadcast (Value.scalar_like scores x) ~dims:(Value.dims scores) in
  let zero = fill 0. in
  let blocked =
    Value.select ~mask:(expand any) ~on_true:(fill Float.neg_infinity) ~on_false:zero
  in
  let mask = expand mask in
  let scores = Value.select ~mask ~on_true:scores ~on_false:blocked in
  let probabilities =
    Value.select ~mask ~on_true:((attention_softmax [@fox]) scores) ~on_false:zero
    |> Value.reshape ~dims:[: batch; kv_heads; rows; keys :]
  in
  Value.matmul ~precision probabilities value
  |> Value.reshape ~dims:[: batch; heads; queries; depth :]
  |> Value.permute ~axes:[: 0; 2; 1; 3 :]
[@@requires
  kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0 && depth > 0 && keys > 0]
;;

module Kv_cache = struct
  type t =
    { key : Value.t [@shape [ batch; capacity; kv_heads; depth ]]
    ; value : Value.t [@shape [ batch; capacity; kv_heads; depth ]]
    ; length : Value.t [@shape []]
    }
  [@@deriving fox]

  let empty ~(type_ : Type.Precision.t) ~batch ~capacity ~kv_heads ~depth =
    let type_, bytes =
      match type_ with
      | Float -> Type.Packed.T Float, 8
      | Float32 -> T Float32, 4
      | Bfloat16 -> T Bfloat16, 2
    in
    let dims = [: batch; capacity; kv_heads; depth :] in
    let (_ : int) =
      Iarray.fold dims ~init:bytes ~f:(fun size n ->
        if n <= 0 || size > Int.max_value / n
        then raise_s [%message "Invalid KV cache shape" (dims : int iarray)];
        size * n)
    in
    let zeros () = Tensor.zeros_of_shape { dims; type_ } |> Value.of_tensor in
    { key = zeros (); value = zeros (); length = Value.of_i64 #0L }
  ;;

  let%fox length (t : t) : (Value.t[@shape []]) = t.length

  let%fox append
    (t : t)
    ~(key : (Value.t[@shape [ batch; steps; kv_heads; depth ]]))
    ~(value : (Value.t[@shape [ batch; steps; kv_heads; depth ]]))
    : t
    =
    let put base ~update = Value.update_slice base ~dim:1 ~start:t.length ~update in
    let steps = (Value.dims key).:(1) in
    { key = put t.key ~update:key
    ; value = put t.value ~update:value
    ; length = Value.add t.length (Value.of_i64 (I64.of_int steps))
    }
  [@@requires steps > 0 && steps <= capacity]
  ;;

  let%fox attend_last
    ?(precision : (Matmul_precision.t[@static]) = `Default)
    (() : (unit[@static]))
    (t : t)
    ~(query : (Value.t[@shape [ batch; 1; q_heads; depth ]]))
    : (Value.t[@shape [ batch; 1; q_heads; depth ]])
    =
    let dims = Value.dims t.key in
    let batch, capacity = dims.:(0), dims.:(1) in
    let positions = Value.indices (Iarray.init capacity ~f:Fn.id) in
    let mask =
      Value.lt positions (Value.broadcast t.length ~dims:[: capacity :])
      |> Value.broadcast ~dims:[: batch; 1; capacity :]
    in
    (grouped_attention ~precision () [@fox]) ~mask ~query ~key:t.key ~value:t.value
  [@@requires kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0]
  ;;
end

let%fox grouped_causal_attention
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  (() : (unit[@static]))
  ~(query : (Value.t[@shape [ batch; time; q_heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  : (Value.t[@shape [ batch; time; q_heads; depth ]])
  =
  let batch = (Value.dims query).:(0) in
  let time = (Value.dims query).:(1) in
  let mask =
    (causal_mask ~queries:time ~keys:time [@fox]) ()
    |> Value.broadcast ~dims:[: batch; time; time :]
  in
  (grouped_attention ~precision () [@fox]) ~mask ~query ~key ~value
[@@requires
  kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0 && depth > 0 && time > 0]
;;

let%fox document_attention
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  (() : (unit[@static]))
  ~(document_starts : (Value.t[@shape [ batch; time ]]))
  ~(query : (Value.t[@shape [ batch; time; q_heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  : (Value.t[@shape [ batch; time; q_heads; depth ]])
  =
  if not (Type.Packed.equal (Value.type_ document_starts) (T Bool))
  then invalid_arg "Fox_nn.document_attention: expected Boolean document starts";
  let batch = (Value.dims query).:(0) in
  let time = (Value.dims query).:(1) in
  let dims = [: batch; time; time :] in
  (* Each true bit starts a fresh segment, even for adjacent one-token documents. The
     first bit only changes the common offset of that row's segment numbers. *)
  let documents = Value.cumsum (Value.cast document_starts Int64) ~dim:1 in
  let expand shape = Value.reshape documents ~dims:shape |> Value.broadcast ~dims in
  let same_document =
    Value.eq (expand [: batch; time; 1 :]) (expand [: batch; 1; time :])
  in
  let causal =
    (causal_mask ~queries:time ~keys:time [@fox]) () |> Value.broadcast ~dims
  in
  let mask = Value.select ~mask:causal ~on_true:same_document ~on_false:causal in
  (grouped_attention ~precision () [@fox]) ~mask ~query ~key ~value
[@@requires
  kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0 && depth > 0 && time > 0]
;;

let%fox fused_grouped_causal_attention
  ?(window : (int option[@static]))
  (() : (unit[@static]))
  ~(query : (Value.t[@shape [ batch; time; q_heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  : (Value.t[@shape [ batch; time; q_heads; depth ]])
  =
  Grouped_attention.apply ~window ~documents:None ~query ~key ~value
[@@requires
  batch > 0
  && time > 0
  && kv_heads > 0
  && q_heads > 0
  && q_heads mod kv_heads = 0
  && depth > 0
  && depth <= 128
  && depth mod 8 = 0]
;;

let%fox fused_document_attention
  ?(window : (int option[@static]))
  ~(slots_per_row : (int[@static]))
  (() : (unit[@static]))
  ~(document_starts : (Value.t[@shape [ batch; time ]]))
  ~(query : (Value.t[@shape [ batch; time; q_heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  : (Value.t[@shape [ batch; time; q_heads; depth ]])
  =
  Grouped_attention.apply
    ~window
    ~documents:(Some (~starts:document_starts, ~slots_per_row))
    ~query
    ~key
    ~value
[@@requires
  batch > 0
  && time >= 2
  && kv_heads > 0
  && q_heads > 0
  && q_heads mod kv_heads = 0
  && depth > 0
  && depth <= 128
  && depth mod 8 = 0]
;;

let%fox packed_attention
  ~(window : (int option[@static]))
  ~(dropout : (float[@static]))
  ?(key : (Value.t[@shape []]) option)
  (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  : (Value.t[@shape [ batch; time; heads; depth ]])
  =
  let ~seed, ~rate =
    match key with
    | None -> ~seed:(Value.of_i64 #0L), ~rate:0.
    | Some seed -> ~seed, ~rate:dropout
  in
  Fused_attention.packed ~seed ~rate ~window qkv
;;

let%fox fused_causal_attention
  ~(dropout : (float[@static]))
  ?(key : (Value.t[@shape []]) option)
  (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  : (Value.t[@shape [ batch; time; heads; depth ]])
  =
  (packed_attention ~window:None ~dropout [@fox]) ?key qkv
;;

let%fox fused_sliding_attention
  ~(window : (int[@static]))
  ~(dropout : (float[@static]))
  ?(key : (Value.t[@shape []]) option)
  (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  : (Value.t[@shape [ batch; time; heads; depth ]])
  =
  (packed_attention ~window:(Some window) ~dropout [@fox]) ?key qkv
;;

let%fox relu (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  let fill scalar = Value.broadcast (Value.scalar_like x scalar) ~dims:(Value.dims x) in
  let zero = fill 0. in
  (* Keep NaNs visible and the tangent zero wherever [x > 0] is false. *)
  let nonpositive =
    Value.select ~mask:(Value.eq x x) ~on_true:zero ~on_false:(fill Float.nan)
  in
  Value.select ~mask:(Value.gt x zero) ~on_true:x ~on_false:nonpositive
;;

let%fox gelu
  ?(approximate : (bool[@static]) = true)
  (() : (unit[@static]))
  (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  match approximate with
  | false -> Value.gelu x
  | true ->
    (* (1 + tanh z) / 2 = sigmoid (2z). *)
    let cube = Value.O.(x * x * x) in
    let z = Value.add x (Value.scale cube 0.044715) in
    Value.mul x (Value.sigmoid (Value.scale z (Float.sqrt (8. /. Float.pi))))
;;

let%fox gelu_tanh (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  let k = Float.sqrt (2. /. Float.pi) in
  let primal x =
    let one = Value.broadcast (Value.scalar_like x 1.) ~dims:(Value.dims x) in
    let cube = Value.O.(x * (x * x)) in
    let z = Value.add x (Value.scale cube 0.044715) in
    let t = Value.tanh (Value.scale z k) in
    Value.mul x (Value.scale (Value.add one t) 0.5)
  in
  (* Keeping only the preactivation lets XLA emit cuBLASLt's GELU_AUX epilogue. With z = k
     x (1 + c x²) and t = tanh z, the derivative is (1+t)/2 * (1 + (1-t) x z'). Recompute
     t in the accumulator precision. *)
  let tangent ~input ~primal:_ dx =
    let widen x =
      match Type.Packed.float_exn (Value.type_ x) with
      | Bfloat16 -> Value.cast x Float32
      | Float | Float32 -> x
    in
    let x = widen input in
    let fill a = Value.broadcast (Value.scalar_like x a) ~dims:(Value.dims x) in
    (* At ±16, tanh has already rounded to ±1 even in Float64. Bound just its derivative
       calculation to avoid 0 × infinity from the cubic term. Ordered comparisons leave
       NaNs alone. *)
    let low = fill (-16.) in
    let high = fill 16. in
    let x = Value.select ~mask:(Value.lt x low) ~on_true:low ~on_false:x in
    let x = Value.select ~mask:(Value.gt x high) ~on_true:high ~on_false:x in
    let one = fill 1. in
    let quad = Value.scale Value.O.(x * x) 0.044715 in
    let scaled = Value.scale x k in
    let t = Value.tanh Value.O.(scaled * (one + quad)) in
    let cdf = Value.scale Value.O.(one + t) 0.5 in
    let x_dz = Value.mul scaled (Value.add one (Value.scale quad 3.)) in
    let derivative = Value.O.(cdf * (one + ((one - t) * x_dz))) in
    let (T dtype) = Value.type_ dx in
    Value.cast (Value.mul derivative (widen dx)) dtype
  in
  Fox_effect.Private.custom_jvp ~primal ~tangent x
;;

let%fox silu (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) = Value.silu x

let shape_spec (shape : Shape.t) =
  Fox.Spec.tensor (Iarray.to_list shape.dims |> List.map ~f:Fox.Dim.const)
;;

let shard_spec layout = shape_spec (Sharding.local_shape layout)
let global_spec layout = shape_spec (Sharding.global layout)

let%fox gather_shards
  ?(replay_in_remat : (bool[@static]) = false)
  ~(layout : (Sharding.t[@static]))
  (() : (unit[@static]))
  (shard : (Value.t[@fox.spec shard_spec layout]))
  : (Value.t[@fox.spec global_spec layout])
  =
  if Mesh.replicas (Sharding.mesh layout) <> Fox.Parallel.axis_size ()
  then invalid_arg "gather_shards: mesh and replica count differ";
  let expected = Sharding.local_shape layout in
  if not (Shape.equal expected (Value.shape shard))
  then invalid_arg "gather_shards: unexpected shard shape or type";
  let global = (Sharding.global layout).dims
  and padded = (Sharding.padded layout).dims in
  Iarray.foldi (Sharding.axes layout) ~init:shard ~f:(fun dim x axis ->
    match axis with
    | None -> x
    | Some axis ->
      let dims = Value.dims x in
      let rows = Fox.Parallel.Group.all_gather ~axis ~replay_in_remat x in
      (* Move the new rank axis immediately before its local tensor dimension and merge
         the pair, restoring the original coordinate order. *)
      let rows =
        if dim = 0
        then rows
        else (
          let axes =
            Iarray.init
              (Iarray.length dims + 1)
              ~f:(fun i -> if i < dim then i + 1 else if i = dim then 0 else i)
          in
          Value.permute rows ~axes)
      in
      let x = Value.reshape rows ~dims:(Iarray.set dims dim padded.:(dim)) in
      if global.:(dim) = padded.:(dim)
      then x
      else Value.slice x ~dim ~start:0 ~stop:global.:(dim))
;;

module Expert_parallel = Expert_parallel
module Block_fp8 = Block_fp8

let%fox swiglu ~(gate : (Value.t[@shape dims])) ~(up : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.mul (Value.silu gate) up
;;

module For_testing = struct
  let packed_attention = Fused_attention.describe
  let grouped_attention = Grouped_attention.describe
  let packed_rotary = Qkv_kernel.describe
end
