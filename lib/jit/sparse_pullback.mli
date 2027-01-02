(** CUDA lowering for a sparse log probability and its pullback. *)

open! Core
open! Fox_core

module Env : sig
  type t = (Openxla.Op.t * Shape.t) Expr.Var.Map.t
end

(** Fold over the graph in dependency order. On CUDA the fused kernel inserts an eligible
    pair of outputs directly into the environment. Checkpoint barriers and calls delimit
    the range of each rewrite. Other equations, including every collective in its original
    order, go through [f]. [report] explains the choice for a recognized normalizer when
    printing HLO. *)
val fold
  :  ?report:(kernel:string -> Sexp.t -> unit)
  -> cuda:bool
  -> Value.t Expr.t
  -> init:Env.t
  -> read:(Value.t Expr.Atom.t -> env:Env.t -> Openxla.Op.t * Shape.t)
  -> region:(Env.t -> (Value.t, Value.t Expr.body) Expr.Region.t -> Env.t)
  -> f:(Env.t -> Value.t Expr.Eq.t -> Env.t)
  -> Env.t
