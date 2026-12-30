open! Core
open! Ox
open! Fox_core

val zeros : int iarray -> Value.t
val gain : int -> Value.t

(** Normal initialization with standard deviation [0.02 / sqrt residuals]. *)
val weight : ?residuals:int -> inputs:int -> outputs:int -> Splittable_random.t -> Value.t

(** Dense products with Float32 outputs. [bf16] rounds the operands only. *)
val%fox linear
  :  bf16:(bool[@static])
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
