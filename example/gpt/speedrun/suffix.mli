(** A document-local next-token predictor for scoring a trained model. *)
open! Core

open! Ox
open! Fox_core

type t [@@deriving fox]

(** [prepare] works once on a host batch of GPT-2 token IDs. Each row contains the inputs
    followed by one more target. Keep the longest matching suffix (up to sixteen tokens)
    with a continuation strictly before the current position. Count every tied
    continuation with equal weight. *)
val prepare : int64 Tensor.Typed.t -> t

(** Mix the learned probability with the empirical continuation frequency. The input and
    result are per-token negative log probabilities in nats. *)
val%fox mix : t -> (Value.t[@shape [ batch; time ]]) -> (Value.t[@shape [ batch; time ]])
