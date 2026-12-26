open! Core
open! Fox_core

let row_parameter x param =
  let dims = Value.dims x in
  match Value.dims param with
  | [: width :] when width = Iarray.last_exn dims -> Value.broadcast param ~dims
  | actual ->
    raise_s
      [%message
        "Expected a vector matching the last axis"
          (actual : int iarray)
          (dims : int iarray)]
;;

let affine x param ~f =
  match param with
  | None -> x
  | Some p -> f x (row_parameter x p)
;;

let require_matrix weight =
  if Iarray.length (Value.dims weight) <> 2
  then invalid_arg "Fox_nn: expected a rank-two weight"
;;

let linear ?bias ~weight x =
  require_matrix weight;
  affine (Value.matmul x weight) bias ~f:Value.add
;;

let embedding ~weight ids =
  require_matrix weight;
  Value.gather weight ~dim:0 ~indices:ids
;;

let layer_norm ?(eps = 1e-5) ?weight ?bias x =
  if not (Float.is_finite eps && Float.(eps > 0.))
  then invalid_arg "Fox_nn.layer_norm: eps must be finite and positive";
  let expand = Value.broadcast ~dims:(Value.dims x) in
  let mean v = Value.mean v ~dims:(`Just [ -1 ]) ~keep_dims:true in
  let centered = Value.sub x (expand (mean x)) in
  let variance = mean (Value.mul centered centered) in
  let eps = Value.broadcast (Value.scalar_like x eps) ~dims:(Value.dims variance) in
  let stdev = Value.sqrt (Value.add variance eps) in
  let normalized = Value.div centered (expand stdev) in
  affine (affine normalized weight ~f:Value.mul) bias ~f:Value.add
;;

let attention_dims x =
  let dims = Value.dims x in
  let batch = Iarray.length dims - 2 in
  if batch < 0 then invalid_arg "Fox_nn: attention requires rank >= 2";
  Iarray.sub dims ~pos:0 ~len:batch, dims.:(batch), dims.:(batch + 1)
;;

let attention_weights ?(causal = false) ~query ~key () =
  let batch, queries, depth = attention_dims query in
  let k_batch, keys, k_depth = attention_dims key in
  if (not ([%equal: int iarray] batch k_batch))
     || depth <> k_depth
     || depth = 0
     || keys = 0
  then invalid_arg "Fox_nn: incompatible attention dimensions";
  let scores = Value.matmul query (Value.transpose key) in
  let scores = Value.scale scores (1. /. Float.sqrt (Float.of_int depth)) in
  let scores =
    match causal with
    | false -> scores
    | true ->
      let dims = Value.dims scores in
      (* Share a single triangular mask across the batch and all attention heads. *)
      let mask =
        Tensor.init Bool ~dims:[: queries; keys :] ~f:(fun i -> i.:(1) <= i.:(0))
        |> Value.of_tensor
        |> Value.broadcast ~dims
      in
      let on_false =
        Value.broadcast (Value.scalar_like scores Float.neg_infinity) ~dims
      in
      Value.select ~mask ~on_true:scores ~on_false
  in
  Value.softmax scores ~dim:(-1)
;;

let scaled_dot_product_attention ?causal ~query ~key ~value () =
  let batch, keys, _ = attention_dims key in
  let v_batch, values, _ = attention_dims value in
  if (not ([%equal: int iarray] batch v_batch)) || keys <> values
  then invalid_arg "Fox_nn: incompatible value dimensions";
  Value.matmul (attention_weights ?causal ~query ~key ()) value
;;

let relu x =
  let zero = Value.broadcast (Value.scalar_like x 0.) ~dims:(Value.dims x) in
  Value.select ~mask:(Value.gt x zero) ~on_true:x ~on_false:zero
;;

let gelu x =
  (* (1 + tanh z) / 2 = sigmoid (2z). *)
  let cube = Value.O.(x * x * x) in
  let z = Value.add x (Value.scale cube 0.044715) in
  Value.mul x (Value.sigmoid (Value.scale z (Float.sqrt (8. /. Float.pi))))
;;

let silu x = Value.mul x (Value.sigmoid x)
