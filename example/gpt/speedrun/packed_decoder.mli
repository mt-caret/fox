(** A single attention block with signed n-gram memory and a copy gate. *)
open! Core

open! Ox
open! Fox_core

type t [@@deriving fox]

(** The ordinary token IDs are [0] through [tokens - 1]. Pass raw FineWeb BOS markers even
    with a tiny vocabulary. *)
val create : tokens:int -> width:int -> seed:int -> t

module Batch : sig
  type t [@@deriving fox]
end

(** Each row includes one final lookahead. Keep the input tensor unchanged for the
    lifetime of the batch. Reject unknown IDs and batches without a valid prediction.
    Return the number of next-token targets used in the mean. *)
val prepare : t -> Tensor.t -> batch:Batch.t * targets:int

(** First-order objective, normalized per valid next-token target. Supply a three-horizon
    schedule, with weights [1, 0, 0] for evaluation. The embedding must come from
    [Ngram.prepare_documents] on the same windows. *)
val%fox loss
  :  batch:Batch.t
  -> schedule:(Value.t[@shape [ 3 ]])
  -> t
  -> (Value.t[@shape [ 1; batch; window - 1; width ]])
  -> (Value.t[@shape []])
