(** Late averages for evaluating a decoder alongside its final iterate. Only the
    projection banks and the two vocabulary tables participate. *)

open! Core
open! Ox
open! Fox_core

type t [@@deriving fox]

(** These two operations just rearrange references. The caller retains ownership of the
    input buffers. *)
val of_model : Model.t -> t

val replace : Model.t -> t -> Model.t
val leaves : t -> Value.t list

(** [snapshot] creates an independent device snapshot under [Fox.pmap]. [update] computes
    an exponential moving average with an update weight of 4/53. [finish] uses the
    averaged projections and interpolates the two vocabulary tables, restoring each
    tensor's current Frobenius norm. *)

val%fox snapshot : t -> t
val%fox update : previous:t -> current:t -> t
val%fox finish : average:t -> current:t -> t
