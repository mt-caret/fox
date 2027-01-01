open! Core

(** Build linear maps or transposes of structured bodies using the same primitive
    evaluators as the enclosing transformation. *)
val rules
  :  direction:[ `Forward | `Reverse ]
  -> evaluate:(Staging.Derivative.t -> Value.t list -> Value.t list)
  -> differentiate:(Partial_eval.Linearization.t -> Staging.Derivative.t)
  -> Jvp.regions
