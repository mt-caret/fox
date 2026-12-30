open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op

(** The returned variables identify rotary pullbacks that are the sole consumer of a
    packed gradient produced by cuDNN attention. *)
val reusable : _ Expr.t -> Expr.Var.Set.t

val lower
  :  X.t
  -> reuse:bool
  -> cos:X.t
  -> sin:X.t
  -> eps:float
  -> query_scale:float
  -> pass:[ `Forward | `Tangent of X.t | `Backward of X.t ]
  -> X.t
