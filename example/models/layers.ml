open! Core
open! Fox_core

let weight ~seed dims =
  Tensor.init Float ~dims ~f:(fun index ->
    let i = Iarray.foldi index ~init:0 ~f:(fun d n j -> (n * dims.:(d)) + j) in
    let n = ((i + 1) * ((2 * seed) + 1)) + (7 * i * i) + (13 * seed) in
    Float.of_int ((n % 101) - 50) /. 200.)
  |> Value.of_tensor
;;

let width x = Iarray.last_exn (Value.dims x)
let expand ~like x = Value.broadcast x ~dims:(Value.dims like)

let linear ?(bias = true) ~seed ~width:out x =
  let projected = Value.matmul x (weight ~seed [: width x; out :]) in
  match bias with
  | false -> projected
  | true ->
    let bias = weight ~seed:(seed + 1) [: out :] |> expand ~like:projected in
    Value.add projected bias
;;

let norm ~seed x =
  let broadcast = expand ~like:x in
  let mean v = Value.mean v ~dims:(`Just [ -1 ]) ~keep_dims:true in
  let centered = Value.sub x (broadcast (mean x)) in
  let variance = mean (Value.mul centered centered) in
  let epsilon = Value.of_float 1e-5 |> expand ~like:variance in
  let stdev = Value.sqrt (Value.add variance epsilon) in
  let normalized = Value.div centered (broadcast stdev) in
  let gain =
    Value.add (broadcast (Value.of_float 1.)) (broadcast (weight ~seed [: width x :]))
  in
  let bias = weight ~seed:(seed + 1) [: width x :] |> broadcast in
  Value.O.((normalized * gain) + bias)
;;

let gelu x =
  (* (1 + tanh z) / 2 = sigmoid (2z). *)
  let cube = Value.O.(x * x * x) in
  let z = Value.add x (Value.scale cube 0.044715) in
  Value.mul x (Value.sigmoid (Value.scale z (Float.sqrt (8. /. Float.pi))))
;;

let mask_future scores =
  let dims = Value.dims scores in
  let mask =
    Tensor.init Bool ~dims ~f:(fun index -> index.:(3) <= index.:(2)) |> Value.of_tensor
  in
  let on_false = Value.broadcast (Value.of_float Float.neg_infinity) ~dims in
  Value.select ~mask ~on_true:scores ~on_false
;;

let attention ~seed ~heads ~key_bias ~causal ~context x =
  let dims = Value.dims x in
  let batch = dims.:(0)
  and time = dims.:(1)
  and width = width x in
  let depth = width / heads in
  let project ?bias seed value =
    let length = (Value.dims value).:(1) in
    linear ?bias ~seed ~width value
    |> Value.reshape ~dims:[: batch; length; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  let q = project seed x in
  let k = project ~bias:key_bias (seed + 2) context in
  let v = project (seed + 4) context in
  let scores = Value.matmul q (Value.transpose k) in
  let scores = Value.scale scores (1. /. Float.sqrt (Float.of_int depth)) in
  let scores =
    match causal with
    | true -> mask_future scores
    | false -> scores
  in
  Value.matmul (Value.softmax scores ~dim:(-1)) v
  |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  |> Value.reshape ~dims:[: batch; time; width :]
  |> linear ~seed:(seed + 6) ~width
;;

let block ?(causal = false) ?memory ?(key_bias = true) ~seed ~heads x =
  let normalized = norm ~seed x in
  let self =
    attention ~seed:(seed + 2) ~heads ~key_bias ~causal ~context:normalized normalized
  in
  let x = Value.add x self in
  let x =
    match memory with
    | None -> x
    | Some context ->
      norm ~seed:(seed + 10) x
      |> attention ~seed:(seed + 12) ~heads ~key_bias ~causal:false ~context
      |> Value.add x
  in
  let width = width x in
  norm ~seed:(seed + 20) x
  |> linear ~seed:(seed + 22) ~width:(4 * width)
  |> gelu
  |> linear ~seed:(seed + 24) ~width
  |> Value.add x
;;
