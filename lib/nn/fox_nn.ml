open! Core
open! Fox_core

let affine x param ~f =
  match param with
  | None -> x
  | Some p -> f x (Value.broadcast p ~dims:(Value.dims x))
;;

let%fox linear
  ~(precision : (Matmul_precision.t[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  let dims = Value.dims x in
  let rank = Iarray.length dims in
  let y =
    if rank <= 2
    then Value.matmul ~precision x weight
    else (
      (* A shared matrix needs one product for all rows. Count rows explicitly because an
         inferred dimension would be ambiguous at zero input width. *)
      let prefix = Iarray.subo dims ~len:(rank - 1) in
      let rows = Iarray.fold prefix ~init:1 ~f:( * ) in
      let inputs = Iarray.last_exn dims in
      let outputs = Iarray.last_exn (Value.dims weight) in
      let flat = Value.reshape x ~dims:[: rows; inputs :] in
      Value.matmul ~precision flat weight
      |> Value.reshape ~dims:(Iarray.append prefix [: outputs :]))
  in
  affine y bias ~f:Value.add
;;

let linear ?(precision = `Default) = linear ~precision [@fox]

let%fox embedding
  ~(weight : (Value.t[@shape [ vocabulary; width ]]))
  (ids : (Value.t[@shape prefix]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  Value.gather weight ~dim:0 ~indices:ids
;;

let embedding = (embedding [@fox])

let%fox layer_norm
  ~(eps : (float[@static]))
  ?(weight : (Value.t[@shape [ width ]]) option)
  ?(bias : (Value.t[@shape [ width ]]) option)
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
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

let layer_norm ?(eps = 1e-5) = layer_norm ~eps [@fox]

let%fox attention_weights
  ~(precision : (Matmul_precision.t[@static]))
  ~(causal : (bool[@static]))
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

let%fox scaled_dot_product_attention
  ~(precision : (Matmul_precision.t[@static]))
  ~(causal : (bool[@static]))
  ~(query : (Value.t[@shape batch @ [ queries; depth ]]))
  ~(key : (Value.t[@shape batch @ [ keys; depth ]]))
  ~(value : (Value.t[@shape batch @ [ keys; width ]]))
  : (Value.t[@shape batch @ [ queries; width ]])
  =
  Value.matmul
    ~precision
    ((attention_weights ~precision ~causal [@fox]) ~query ~key)
    value
;;

let attention_weights ?(precision = `Default) ?(causal = false) ~query ~key () =
  (attention_weights ~precision ~causal [@fox]) ~query ~key
;;

let scaled_dot_product_attention
  ?(precision = `Default)
  ?(causal = false)
  ~query
  ~key
  ~value
  ()
  =
  (scaled_dot_product_attention ~precision ~causal [@fox]) ~query ~key ~value
;;

let%fox relu (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  let zero = Value.broadcast (Value.scalar_like x 0.) ~dims:(Value.dims x) in
  Value.select ~mask:(Value.gt x zero) ~on_true:x ~on_false:zero
;;

let%fox gelu (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  (* (1 + tanh z) / 2 = sigmoid (2z). *)
  let cube = Value.O.(x * x * x) in
  let z = Value.add x (Value.scale cube 0.044715) in
  Value.mul x (Value.sigmoid (Value.scale z (Float.sqrt (8. /. Float.pi))))
;;

let%fox silu (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  Value.mul x (Value.sigmoid x)
;;

let relu = (relu [@fox])
let gelu = (gelu [@fox])
let silu = (silu [@fox])
