(** One data-parallel update. Accumulate per-replica gradients before reducing them so
    that the optimizer communicates once per update. *)

open! Core
open! Ox
open! Fox_core

module Schedule : sig
  type t [@@deriving fox]

  (** Keep the full rate for 30% of the run, then decay linearly. [step] starts at 1. *)
  val create : step:int -> steps:int -> t
end

module State : sig
  type t [@@deriving fox]

  val leaves : t -> Value.t list
  val params : t -> Model.t

  val%fox create : Model.t -> t
end

val%fox evaluate
  :  config:(Model.Config.t[@static])
  -> Model.t
  -> Ngram.Batch.t
  -> (Value.t[@shape []])

(** Add one of [count] equally sized microbatches. Each window has one more token than the
    number of next-token predictions. *)
val%fox accumulate
  :  config:(Model.Config.t[@static])
  -> count:(int[@static])
  -> carry:State.t
  -> input:Ngram.Batch.t
  -> carry:State.t * output:unit

(** Average gradients across replicas. Update the projection banks with Muon and the
    embeddings, classifier and gains with AdamW. Update any signed n-gram rows using their
    running RMS. Clear accumulators and return the global mean loss. *)
val%fox finish
  :  config:(Model.Config.t[@static])
  -> State.t
  -> Schedule.t
  -> state:State.t * loss:(Value.t[@shape []])
