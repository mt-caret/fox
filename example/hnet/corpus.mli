open! Core
open! Ox
open! Fox_core

(** Raw bytes, split before drawing windows. Neither inputs nor targets cross the 90%
    training cut. *)
type t

val create : string -> context:int -> batch:int -> t
val sample : t -> rng:Splittable_random.t -> Value.t

(** Evenly spaced windows in the held-out suffix. Each target byte is evaluated at most
    once. *)
val validation : t -> batches:int -> Value.t iarray
