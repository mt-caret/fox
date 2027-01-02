open! Core
open! Ox
open! Fox_core

type products =
  | Float32
  | Bfloat16_inputs
  | Bfloat16_products
  | Bfloat16_mixed_ssd
[@@deriving sexp_of]

val zeros : int iarray -> Value.t
val gain : int -> Value.t

(** Normal initialization with standard deviation [0.02 / sqrt residuals]. *)
val weight : ?residuals:int -> inputs:int -> outputs:int -> Splittable_random.t -> Value.t

(** The layer returns Float32 in all modes. [Bfloat16_inputs] widens the dot result and
    the two backward products to Float32. [Bfloat16_products] keeps the dot result in
    Bfloat16 until the cast, so its incoming gradient and both backward products are also
    Bfloat16. [Bfloat16_mixed_ssd] is identical for dense products and also uses Bfloat16
    in the mixer. *)
val%fox linear
  :  products:(products[@static])
  -> weight:(Value.t[@shape [ inputs; outputs ]])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ outputs ]])

val%fox norm
  :  weight:(Value.t[@shape [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** Store each named parameter across a stack of identical layers in execution order. Each
    tensor retains its rank, so the matrix-only weight decay policy still excludes gains
    and biases. *)
module Stack (Block : Treeable.S) : sig
  include Treeable.S

  (** Join host tensors with equal shapes along their first axis. *)
  val create : Block.t iarray -> t

  (** Supply the layer count used by [create]. Empty stacks always return [init]. *)
  val fold : t -> layers:int -> init:'a -> f:('a -> Block.t -> 'a) -> 'a

  val is_empty : t -> bool
  val fox_spec : t Fox.Spec.t
end
