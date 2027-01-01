open! Core
open! Fox_core

type format =
  | Blockwise
  | Mxfp8
[@@deriving sexp_of]

type operand =
  | Activation
  | Weight
[@@deriving sexp_of]

let tile ~format ~operand =
  match format, operand with
  | Blockwise, Activation -> ~height:1, ~width:128
  | Blockwise, Weight -> ~height:128, ~width:128
  | Mxfp8, (Activation | Weight) -> ~height:1, ~width:32
;;

let grid_spec ~format ~operand =
  let ~height, ~width = tile ~format ~operand in
  let blocks axis size =
    if size = 1
    then Fox.Dim.var axis
    else Fox.Dim.(Div (Add (var axis, const (size - 1)), const size))
  in
  Fox.Spec.tensor [ blocks "rows" height; blocks "columns" width ]
;;

(* Binary search the exponent with exact Float32 powers of two. A log/exp round-trip can
   cross the threshold for a maximum of exactly 448 * 2^e. *)
let%fox mx_scale (peak : (Value.t[@shape [ rows; columns ]]))
  : (Value.t[@shape [ rows; columns ]])
  =
  let constant x = Value.broadcast (Value.scalar_like peak x) ~dims:(Value.dims peak) in
  let too_small scale = Value.gt peak (Value.scale scale 448.) in
  let candidate =
    List.fold [ 64; 32; 16; 8; 4; 2; 1 ] ~init:(constant 1.) ~f:(fun scale exponent ->
      let factor =
        Value.select
          ~mask:(too_small scale)
          ~on_true:(constant (Float.ldexp 1. exponent))
          ~on_false:(constant (Float.ldexp 1. (-exponent)))
      in
      Value.mul scale factor)
  in
  Value.select
    ~mask:(too_small candidate)
    ~on_true:(Value.scale candidate 2.)
    ~on_false:candidate
;;

let%fox expand
  ~(format : (format[@static]))
  ~(operand : (operand[@static]))
  ~(scales : (Value.t[@fox.spec grid_spec ~format ~operand]))
  ~(like : (Value.t[@shape [ rows; columns ]]))
  : (Value.t[@shape [ rows; columns ]])
  =
  let ~height, ~width = tile ~format ~operand in
  let rb = (Value.dims scales).:(0) in
  let cb = (Value.dims scales).:(1) in
  let dims = Value.dims like in
  Value.reshape scales ~dims:[: rb; 1; cb; 1 :]
  |> Value.broadcast ~dims:[: rb; height; cb; width :]
  |> Value.reshape ~dims:[: rb * height; cb * width :]
  |> Value.slice ~dim:0 ~start:0 ~stop:dims.:(0)
  |> Value.slice ~dim:1 ~start:0 ~stop:dims.:(1)
;;

let%fox quantize
  ~(format : (format[@static]))
  ~(operand : (operand[@static]))
  (x : (Value.t[@shape [ rows; columns ]]))
  : values:(Value.t[@shape [ rows; columns ]])
    * scales:(Value.t[@fox.spec grid_spec ~format ~operand])
  =
  let x =
    match Value.type_ x with
    | T Float32 -> x
    | T Bfloat16 -> Value.cast x Float32
    | _ -> invalid_arg "Block_fp8.quantize: expected Float32 or Bfloat16"
  in
  let ~height, ~width = tile ~format ~operand in
  let padding size ~block = (block - (size % block)) % block in
  let rows = (Value.dims x).:(0) in
  let columns = (Value.dims x).:(1) in
  let below = padding rows ~block:height in
  let right = padding columns ~block:width in
  let tiles =
    Value.pad x ~padding:[: ~before:0, ~after:below; ~before:0, ~after:right :]
    |> Value.reshape
         ~dims:[: (rows + below) / height; height; (columns + right) / width; width :]
  in
  let tile_constant x =
    Value.broadcast (Value.scalar_like tiles x) ~dims:(Value.dims tiles)
  in
  let magnitude = Value.maximum tiles (Value.neg tiles) in
  let peak =
    Value.select
      ~mask:(Value.lt magnitude (tile_constant Float.infinity))
      ~on_true:magnitude
      ~on_false:(tile_constant 0.)
    |> Value.max ~dims:(`Just [ 1; 3 ])
  in
  let constant x = Value.broadcast (Value.scalar_like peak x) ~dims:(Value.dims peak) in
  let step =
    match format with
    | Blockwise -> Value.div peak (constant 448.)
    | Mxfp8 -> (mx_scale [@fox]) peak
  in
  let scales =
    Value.select
      ~mask:(Value.eq peak (constant 0.))
      ~on_true:(constant 1.)
      ~on_false:(Value.maximum step (constant 0x1p-126))
  in
  let scale = (expand ~format ~operand [@fox]) ~scales ~like:x in
  let values = Value.round_e4m3fn (Value.div x scale) in
  let values =
    match format with
    | Blockwise -> values
    | Mxfp8 ->
      (* With a 2^120 scale, finite magnitudes in [248, 256) round to 256.
         Decoding would give 2^128. Use the adjacent E4M3 value 240 in those
         lanes only. Infinities have code ±448 and retain their usual behavior. *)
      let constant c = Value.broadcast (Value.scalar_like x c) ~dims:(Value.dims x) in
      let magnitude = Value.maximum values (Value.neg values) in
      Value.select
        ~mask:(Value.eq scale (constant 0x1p120))
        ~on_true:
          (Value.select
             ~mask:(Value.eq magnitude (constant 256.))
             ~on_true:(Value.scale values (240. /. 256.))
             ~on_false:values)
        ~on_false:values
  in
  ~values, ~scales
;;

let%fox dequantize
  ~(format : (format[@static]))
  ~(operand : (operand[@static]))
  ~(values : (Value.t[@shape [ rows; columns ]]))
  ~(scales : (Value.t[@fox.spec grid_spec ~format ~operand]))
  : (Value.t[@shape [ rows; columns ]])
  =
  (match Value.type_ values, Value.type_ scales with
   | T Float32, T Float32 -> ()
   | _ -> invalid_arg "Block_fp8.dequantize: expected Float32 values and scales");
  Value.mul values ((expand ~format ~operand [@fox]) ~scales ~like:values)
;;
