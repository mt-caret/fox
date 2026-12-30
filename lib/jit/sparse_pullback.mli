(** CUDA lowering for a sparse log probability and its pullback. *)

open! Core
open! Fox_core

module Env : sig
  type t = (Openxla.Op.t * Shape.t) Expr.Var.Map.t
end

(** Fold over the graph in dependency order. On CUDA one eligible pair of outputs is
    inserted directly into the environment by the fused kernel. All other equations,
    including every collective in its original order, go through [f]. *)
val fold
  :  cuda:bool
  -> Value.t Expr.t
  -> init:Env.t
  -> read:(Value.t Expr.Atom.t -> env:Env.t -> Openxla.Op.t * Shape.t)
  -> f:(Env.t -> Value.t Expr.Eq.t -> Env.t)
  -> Env.t
