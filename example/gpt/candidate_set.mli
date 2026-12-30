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
