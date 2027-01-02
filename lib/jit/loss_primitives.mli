(** The public [Fox_loss.Sparse] functions and the sparse loss fusion share these
    declarations. A matching name alone conveys no information about another primitive. *)

open! Core
open! Fox_core

val soft_cap : Value.t -> limit:float -> Value.t
val slope : Value.t -> limit:float -> Value.t
val online_log_softmax : Value.t -> Value.t
val online_shape : Shape.t -> Shape.t Or_error.t
val as_cap : 'a Op.t -> part:[ `Value | `Slope ] -> (input:'a * limit:float) option
val as_online : 'a Op.t -> 'a option
