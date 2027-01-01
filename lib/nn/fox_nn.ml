open! Core
open! Fox_core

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
  Value.For_backend.fused_layer_norm x ~weight ~eps ~pass:Forward
;;

module Rotary = Rotary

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

let%fox attention_weights
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  ?(causal : (bool[@static]) = false)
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
  let scores = Value.matmul ~precision query (Value.transpose key) in
  let scores = Value.scale scores (1. /. Float.sqrt (Float.of_int depth)) in
  let scores =
    match causal with
    | false -> scores
    | true ->
      let dims = Value.dims scores in
      let mask = (causal_mask ~queries ~keys [@fox]) () |> Value.broadcast ~dims in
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
  (() : (unit[@static]))
  ~(query : (Value.t[@shape batch @ [ queries; depth ]]))
  ~(key : (Value.t[@shape batch @ [ keys; depth ]]))
  ~(value : (Value.t[@shape batch @ [ keys; width ]]))
  : (Value.t[@shape batch @ [ queries; width ]])
  =
  Value.matmul
    ~precision
    ((attention_weights ~precision ~causal () [@fox]) ~query ~key)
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
  (match Value.type_ mask with
   | T Bool -> ()
   | _ -> invalid_arg "Fox_nn.grouped_attention: expected a Boolean visibility mask");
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
  (match Value.type_ document_starts with
   | T Bool -> ()
   | _ -> invalid_arg "Fox_nn.document_attention: expected Boolean document starts");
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
  Value.For_backend.fused_grouped_attention
    { inputs = { query; key; value }; documents = None; window; pass = Forward }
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
  Value.For_backend.fused_grouped_attention
    { inputs = { query; key; value }
    ; documents = Some { starts = document_starts; slots_per_row }
    ; window
    ; pass = Forward
    }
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

let%fox fused_causal_attention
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
  Value.For_backend.fused_attention ~seed ~rate ~pass:`Forward qkv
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
      match Value.type_ x with
      | T Bfloat16 -> Value.cast x Float32
      | _ -> x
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
