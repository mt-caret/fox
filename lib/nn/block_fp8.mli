(** Local block calibration for E4M3FN projections. This is a numerical reference. Values
    and scales travel as Float32, including on accelerators. *)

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

(** The last axis is the contracting axis. [Blockwise] uses 1 × 128 activation tiles and
    128 × 128 weight tiles. [Mxfp8] uses 1 × 32 groups for both operands. Return [values]
    with the original dimensions and [scales] with one multiplier per tile, rounding the
    grid dimensions up to include partial tiles.

    Inputs can be Float32 or Bfloat16. Use the largest finite magnitude in each tile,
    divided by 448. Round this ratio up to a power of two for [Mxfp8] so the scale is
    exactly representable in E8M0. Floor nonzero scales at 2^-126 for portable Float32
    arithmetic. Tiles with no finite nonzero input use a unit scale.

    Round [x / scale] to nearest E4M3FN, ties to even. At the largest [Mxfp8] scale
    [2^120], limit finite inputs to ±240 after rounding. The next magnitude, 256, would
    reconstruct as [2^128] and overflow Float32. Preserve NaNs and signed zeros and
    saturate infinities at ±448. A nonfinite input never changes a neighbour's scale. *)
val%fox quantize
  :  format:(format[@static])
  -> operand:(operand[@static])
  -> (Value.t[@shape [ rows; columns ]])
  -> values:(Value.t[@shape [ rows; columns ]])
     * scales:(Value.t[@fox.spec grid_spec ~format ~operand])

(** Multiply Float32 values by their corresponding Float32 scales. The operand and
    orientation must match [quantize]. *)
val%fox dequantize
  :  format:(format[@static])
  -> operand:(operand[@static])
  -> values:(Value.t[@shape [ rows; columns ]])
  -> scales:(Value.t[@fox.spec grid_spec ~format ~operand])
  -> (Value.t[@shape [ rows; columns ]])

(** Project the final axis and share [weight] across all leading axes. The input, weight,
    optional bias and result share a type, either Float32 or Bfloat16. Round the operands
    as in [quantize], multiply reconstructed Float32 values with the highest dot precision
    and cast the result back before adding the bias.

    Reverse mode uses a quantized training rule. For a flattened [m × k] activation and
    [k × n] weight the forward product groups over [k], the input cotangent over [n], and
    the weight cotangent over [m]. Recompute every group from the original operands and
    output cotangent. Retain inputs in their original type. Each product widens its
    operands internally and casts its result back to the input type. Treat both operands
    of the weight gradient as activations. The bias gradient uses the incoming cotangent
    directly.

    These are surrogate gradients. This VJP-only rule does not support forward mode. *)
val%fox linear
  :  format:(format[@static])
  -> ?bias:(Value.t[@shape [ outputs ]])
  -> weight:(Value.t[@shape [ inputs; outputs ]])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ outputs ]])
