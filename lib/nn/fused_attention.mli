open! Core
open! Fox

val packed : seed:Value.t -> rate:float -> window:int option -> Value.t -> Value.t

(** Only the packed cuDNN pullback produces a QKV buffer with V already in place. *)
val is_packed_gradient : Primitive.t -> bool

val describe
  :  Primitive.t
  -> (direction:[ `Forward | `Backward ] * window:int option) option
