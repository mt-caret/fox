(** Lower large, materialized BF16 GELUs on CUDA. *)

open! Core
open! Fox_core

(** Return a replacement for each recognized equation, or [None] to use the same lowering
    as for other pointwise operations. *)
val prepare
  :  client:Openxla.Client.t option
  -> builder:Openxla.Builder.t
  -> Value.t Expr.t
  -> env:(Openxla.Op.t * Shape.t) Expr.Var.Map.t
  -> Expr.Var.t
  -> Openxla.Op.t option
