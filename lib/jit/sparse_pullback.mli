(** CUDA lowering for a sparse log probability and its pullback. *)

open! Core
open! Fox_core

module Env : sig
  type t = (Openxla.Op.t * Shape.t) Expr.Var.Map.t
end

(** Fold over the graph in dependency order. On CUDA the fused kernel inserts an eligible
    pair of outputs directly into the environment before the first checkpoint replay. Keep
    the entire suffix from that replay in order. All other equations, including every
    collective in its original order, go through [f].

    At 6,144 or 8,192 classes, a private batched Bfloat16 projection with a per-group
    channel bias and sampling offsets can retain two tiles across the reduction. Round
    after adding the bias, apply the smooth cap, then add the Float32 offsets. *)
val fold
  :  cuda:bool
  -> Value.t Expr.t
  -> init:Env.t
  -> read:(Value.t Expr.Atom.t -> env:Env.t -> Openxla.Op.t * Shape.t)
  -> f:(Env.t -> Value.t Expr.Eq.t -> Env.t)
  -> Env.t
