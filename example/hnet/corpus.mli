open! Core
open! Ox
open! Fox_core

(** Raw bytes, split before drawing windows. Neither inputs nor targets cross the training
    cut. *)
type t

(** [split_byte] is the zero-based index of the first held-out byte. It defaults to 90% of
    the file length, rounded down. *)
val create : ?split_byte:int -> string -> context:int -> batch:int -> t

val split_byte : t -> int
val sample : t -> rng:Splittable_random.t -> Value.t

(** Evenly spaced windows in the held-out suffix. Each target byte is evaluated at most
    once. *)
val validation : t -> batches:int -> Value.t iarray
