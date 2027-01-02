open! Core
open! Ox
open! Fox_core

(** A shared output vocabulary for one local microbatch. [targets] indexes [ids]. *)
type t =
  { ids : Value.t [@shape [ classes ]]
  ; targets : Value.t [@shape [ batch; time ]]
  }
[@@deriving fox]

(** [step] is the one-based microbatch number, [replica] is zero-based. Include each
    distinct target once, then fill the remaining slots from a deterministic permutation
    of the vocabulary. Reject overflow before dispatch. *)
val create
  :  vocabulary:int
  -> classes:int
  -> replica:int
  -> replicas:int
  -> step:int
  -> Value.t
  -> t

module Frequency : sig
  type t

  (** Rank IDs by decreasing target count, then by increasing ID. [vocabulary] excludes
      the optional copy gate. The ranking stays empty until [labels] targets have arrived. *)
  val create : vocabulary:int -> labels:int -> t

  (** Observe a training batch [count; batch; time + 1] after drawing all its candidates.
      Count only the successors, stopping at the requested prefix. Ignore later batches. *)
  val observe : t -> Tensor.t -> unit
end

type sampling =
  | Rotating
  | Corrected
  | Stratified of Frequency.t

(** Always keep each distinct positive target. In [Corrected] a uniform sample without
    replacement estimates the remaining mass. [Stratified] first spends up to one third of
    the available negative slots on the highest-ranked remaining IDs and samples the rest
    uniformly. With [reserve_last] the final vocabulary entry is kept with unit weight.
    Return the log inverse inclusion weights for both estimators, [None] for [Rotating]. *)
val draw
  :  sampling:sampling
  -> seed:int
  -> reserve_last:bool
  -> vocabulary:int
  -> classes:int
  -> replica:int
  -> replicas:int
  -> step:int
  -> Value.t
  -> selection:t * log_inverse:Value.t option
