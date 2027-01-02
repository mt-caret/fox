open! Core

(** The operands are the input, weight and key. Only the pullback uses the key. *)
val forward : unit -> Fox_jit.Primitive.context -> Openxla.Op.t

(** Each product needs just the cotangent, the opposite operand and the key. *)
val backward : [ `Input | `Weight ] -> Fox_jit.Primitive.context -> Openxla.Op.t
