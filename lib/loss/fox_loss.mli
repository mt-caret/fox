(** Differentiable scalar losses. Predictions and targets must have identical shapes and
    floating-point precision. *)

open! Core
open! Fox_core

(** Mean cross-entropy of logits over the last axis. Targets are dense class
    probabilities. Rows of all zeros mask examples. The sum of the targets must be
    positive. *)
val%fox cross_entropy
  :  targets:(Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape []])

(** Mean binary cross-entropy of logits, with targets in [0, 1]. *)
val%fox binary_cross_entropy
  :  targets:(Value.t[@shape dims])
  -> (Value.t[@shape dims])
  -> (Value.t[@shape []])

(** Mean squared error over all elements. *)
val%fox mse
  :  targets:(Value.t[@shape dims])
  -> (Value.t[@shape dims])
  -> (Value.t[@shape []])

module Sparse = Sparse
