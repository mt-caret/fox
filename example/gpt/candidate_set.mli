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

type sampling =
  | Rotating
  | Corrected

(** Always keep each distinct positive target. In [Corrected] a uniform sample without
    replacement estimates the remaining mass. With [reserve_last] the final vocabulary
    entry is also kept with unit weight. Return the logarithm of one over each class's
    conditional inclusion probability for [Corrected], [None] for [Rotating]. *)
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
