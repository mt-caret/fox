open! Core
open! Ox_kernel
open! Fox_core
module Env = Sparse_pullback.Env

(** Wrap the ordinary equation lowering only for eligible CUDA pullbacks. The graph and
    cache keys stay unchanged. Each call builds a fresh set of replacements. *)
val specialize
  :  client:Openxla.Client.t option
  -> mode:[ `Default | `Packed | `Fused ]
  -> Value.t Expr.t
  -> read:(Value.t Expr.Atom.t -> env:Env.t -> Openxla.Op.t * Shape.t)
  -> f:(Env.t -> Value.t Expr.Eq.t -> Env.t)
  -> Env.t
  -> Value.t Expr.Eq.t
  -> Env.t
