open! Core
open! Ox
open! Fox_core

type products =
  | Float32
  | Bfloat16_inputs
  | Bfloat16_products
[@@deriving sexp_of]

val zeros : int iarray -> Value.t
val gain : int -> Value.t

(** Normal initialization with standard deviation [0.02 / sqrt residuals]. *)
val weight : ?residuals:int -> inputs:int -> outputs:int -> Splittable_random.t -> Value.t

(** The layer returns Float32 in all modes. [Bfloat16_inputs] widens the dot result and
    the two backward products to Float32. [Bfloat16_products] keeps the dot result in
    Bfloat16 until the cast, so its incoming gradient and both backward products are also
    Bfloat16. *)
val%fox linear
  :  products:(products[@static])
  -> weight:(Value.t[@shape [ inputs; outputs ]])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ outputs ]])

val%fox norm
  :  weight:(Value.t[@shape [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** Parameter tree for a variable number of layers, stored in execution order. *)
module Stack (Block : Treeable.S) : sig
  include Treeable.S with type t = Block.t iarray

  val fox_spec : t Fox.Spec.t
end
