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

(** Pack a backward pass for the two FP8 matrix products and Float32 bias sum. These
    layouts have no output alias, even when the input is private. *)
val supports_gradient_packing : rows:int -> time:int -> heads:int -> depth:int -> bool

val packed_gradient
  :  X.t
  -> cos:X.t
  -> sin:X.t
  -> eps:float
  -> query_scale:float
  -> dy:X.t
  -> scale:X.t
  -> Fp8_layout.t
