(** Quartet II projections for training with NVFP4. *)

open! Core
open! Fox

(** [linear ~key ~weight x] approximates [x] times the transpose of [weight]. Both
    matrices and the result are Bfloat16. Each dimension must be a positive multiple
    of 128. The forward pass chooses between two scales per block of 16 elements. The
    pullback estimates both products with randomized Hadamard rotations and corrected
    block scales. Pass a fresh scalar Int64 [key] for each site and step. Reusing a key
    repeats the rotation and rounding noise.

    Use inside [Fox.jit] on CPU or CUDA. CPU decodes the packed values for a regular dot.
    CUDA can use a native scaled dot on Blackwell. The stochastic pullback supports
    first-order reverse mode only. Freezing either operand skips its gradient while
    preserving the random stream used for the other gradient. *)
val%fox linear
  :  key:(Value.t[@shape []])
  -> weight:(Value.t[@shape [ output; input ]])
  -> (Value.t[@shape [ tokens; input ]])
  -> (Value.t[@shape [ tokens; output ]])
