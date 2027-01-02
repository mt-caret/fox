open! Core
open! Ox
open! Fox_core

type t =
  { gain : Value.t [@shape [ width ]]
  ; input : Value.t [@shape [ width; (2 * width) + channels + heads ]]
  ; kernel : Value.t [@shape [ 4; channels ]]
  ; bias : Value.t [@shape [ channels ]]
  ; dt_bias : Value.t [@shape [ heads ]]
  ; log_a : Value.t [@shape [ heads ]]
  ; skip : Value.t [@shape [ heads ]]
  ; gate_gain : Value.t [@shape [ 2 * width ]]
  ; output : Value.t [@shape [ 2 * width; width ]]
  }
[@@deriving fox]

let create ~width ~depth ~state ~residuals rng =
  let inner = 2 * width in
  if width <= 0 || depth <= 0 || inner % depth <> 0 || state <= 0 || residuals <= 0
  then
    raise_s
      [%message
        "Invalid Mamba-2 dimensions"
          (width : int)
          (depth : int)
          (state : int)
          (residuals : int)];
  let heads = inner / depth in
  let channels = inner + (2 * state) in
  let sample dims f =
    Tensor.init Float32 ~dims ~f:(fun _ -> Float32.of_float (f ())) |> Value.of_tensor
  in
  let convolution dims =
    sample dims (fun () -> Splittable_random.float rng ~lo:(-0.5) ~hi:0.5)
  in
  let dt_bias =
    sample [: heads :] (fun () ->
      let log_dt =
        Splittable_random.float rng ~lo:(Float.log 0.001) ~hi:(Float.log 0.1)
      in
      (* Invert softplus so each head starts with a log-uniform time step. *)
      Float.log (Float.expm1 (Float.exp log_dt)))
  in
  let log_a =
    sample [: heads :] (fun () -> Float.log (Splittable_random.float rng ~lo:1. ~hi:16.))
  in
  { gain = Layers.gain width
  ; input = Layers.weight ~inputs:width ~outputs:(inner + channels + heads) rng
  ; kernel = convolution [: 4; channels :]
  ; bias = convolution [: channels :]
  ; dt_bias
  ; log_a
  ; skip = Layers.gain heads
  ; gate_gain = Layers.gain inner
  ; output = Layers.weight ~inputs:inner ~outputs:width ~residuals rng
  }
;;

let%fox convolve
  ~(kernel : (Value.t[@shape [ 4; channels ]]))
  ~(bias : (Value.t[@shape [ channels ]]))
  (x : (Value.t[@shape [ batch; time; channels ]]))
  : (Value.t[@shape [ batch; time; channels ]])
  =
  let dims = Value.dims x in
  let time = dims.:(1) in
  let zero = ~before:0, ~after:0 in
  let padded = Value.pad x ~padding:[: zero; ~before:3, ~after:0; zero :] in
  let init = Value.broadcast bias ~dims in
  List.fold [ 0; 1; 2; 3 ] ~init ~f:(fun acc i ->
    let w = Value.slice kernel ~dim:0 ~start:i ~stop:(i + 1) |> Value.broadcast ~dims in
    let input = Value.slice padded ~dim:1 ~start:i ~stop:(i + time) in
    Value.add acc (Value.mul input w))
  |> Value.silu
;;

let%fox softplus (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  let dims = Value.dims x in
  let constant v = Value.broadcast (Value.scalar_like x v) ~dims in
  let correction =
    Value.minimum x (Value.neg x) |> Value.exp |> Value.add (constant 1.) |> Value.log
  in
  Value.add (Value.maximum x (constant 0.)) correction
;;

let%fox forward
  ~(block : (int[@static]))
  ~(products : (Layers.products[@static]))
  ({ gain; input; kernel; bias; dt_bias; log_a; skip; gate_gain; output } : t)
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let dims = Value.dims x in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let inner = 2 * dims.:(2) in
  let heads = (Value.dims log_a).:(0) in
  let depth = inner / heads in
  let channels = (Value.dims bias).:(0) in
  let state = (channels - inner) / 2 in
  let linear = Layers.linear ~products [@fox] in
  let projected = (Layers.norm [@fox]) ~weight:gain x |> linear ~weight:input in
  let slice x ~start ~length = Value.slice x ~dim:2 ~start ~stop:(start + length) in
  let gate = slice projected ~start:0 ~length:inner |> Value.silu in
  let hidden =
    slice projected ~start:inner ~length:channels |> (convolve [@fox]) ~kernel ~bias
  in
  let write = slice hidden ~start:inner ~length:state in
  let read = slice hidden ~start:(inner + state) ~length:state in
  let features =
    slice hidden ~start:0 ~length:inner
    |> Value.reshape ~dims:[: batch; time; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  let per_head x = Value.broadcast x ~dims:[: batch; time; heads :] in
  let dt =
    slice projected ~start:(inner + channels) ~length:heads
    |> Value.add (per_head dt_bias)
    |> (softplus [@fox])
  in
  let log_decay =
    Value.mul dt (per_head (Value.neg (Value.exp log_a)))
    |> Value.permute ~axes:[: 0; 2; 1 :]
  in
  let scale s =
    let s = Value.permute s ~axes:[: 0; 2; 1 :] in
    let s = Value.reshape s ~dims:[: batch; heads; time; 1 :] in
    Value.mul features (Value.broadcast s ~dims:(Value.dims features))
  in
  let low_precision =
    match products with
    | Bfloat16_mixed_ssd -> true
    | Float32 | Bfloat16_inputs | Bfloat16_products -> false
  in
  let mixed =
    (Ssd.scan ~mixed:low_precision ~block [@fox]) ~log_decay ~write ~read (scale dt)
    |> Value.add (scale (per_head skip))
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    |> Value.reshape ~dims:[: batch; time; inner :]
  in
  Value.mul mixed gate
  |> (Layers.norm [@fox]) ~weight:gate_gain
  |> linear ~weight:output
  |> Value.add x
;;
