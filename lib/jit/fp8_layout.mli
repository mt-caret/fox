open! Core
open! Ox_kernel
open Openxla

(** Two decoded E4M3FN layouts of the scaled gradient and Float32 partial sums of the
    unscaled gradient. *)
type t =
  { by_token : Op.t
  ; by_channel : Op.t
  ; bias_sums : Op.t
  }

(** [run] writes two complete matrices of bytes and a partial sum per channel for each
    group of [tile_rows] tokens. *)
val layouts
  :  tokens:int
  -> channels:int
  -> tile_rows:int
  -> run:(results:Shape.t iarray -> Op.t iarray)
  -> t

val check_scale : Op.t -> unit
val supports_squared_relu : tokens:int -> channels:int -> bool

(** [bounded] applies the mask from the fixed-scale contraction before the squared ReLU
    pullback. *)
val squared_relu : bounded:bool -> pre:Op.t -> cotangent:Op.t -> scale:Op.t -> t

module Contraction : sig
  type operand =
    | Incoming
    | Weight

  val factor : operand -> float

  (** The gradient of the contraction input and one native matrix product consume opposite
      layouts of each operand. Return the first as E4M3FN bytes and the second as a
      decoded Bfloat16 matrix for the native lowering. [matrix] is the Bfloat16 operand or
      its original Float32 widening. *)
  val pack
    :  operand
    -> matrix:Op.t
    -> scale:Op.t
    -> inverse:Op.t
    -> dot:Op.t * remaining:Op.t

  (** Apply the masked squared ReLU pullback to six 128-term partial products. *)
  val fused : incoming:Op.t -> weight:Op.t -> pre:Op.t -> scale:Op.t -> t

  (** Multiply a BF16 cotangent by the original row-major BF16 weights and apply the
      unmasked squared ReLU pullback. Only the resulting expansion gradients use FP8. *)
  val bf16 : incoming:Op.t -> weight:Op.t -> pre:Op.t -> scale:Op.t -> t
end
