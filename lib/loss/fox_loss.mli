(** Differentiable scalar losses. Predictions and targets must have identical shapes and
    floating-point precision. *)

open! Core
open! Fox_core

(** Mean cross-entropy of logits over the last axis. Targets are dense class
    probabilities. Rows of all zeros mask examples. The sum of the targets must be
    positive. *)
val cross_entropy : targets:Value.t -> Value.t -> Value.t

(** Mean binary cross-entropy of logits, with targets in [0, 1]. *)
val binary_cross_entropy : targets:Value.t -> Value.t -> Value.t

(** Mean squared error over all elements. *)
val mse : targets:Value.t -> Value.t -> Value.t

module Sparse = Sparse
