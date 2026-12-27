(** Reproducible host-side sampling. Keys behave as immutable values. Reusing a key
    repeats the sample. Generate fresh inputs outside a jitted function and pass them in
    so the trace cache does not freeze a sampled value. *)

open! Core
open! Fox_core

type t

val key : int -> t

(** Two reproducible, independent branches of the input key. *)
val split : t -> left:t * right:t

(** Derive a key for a step, layer or sample without replaying earlier steps. Use one
    derivation scheme per key. In particular, [fold_in t 0] is the left branch of
    [split t]. Split first to give different consumers their own keys. *)
val fold_in : t -> int -> t

(** Independent Gaussian entries. Defaults to a standard normal in float64. *)
val normal
  :  ?type_:Type.Precision.t
  -> ?mean:float
  -> ?std:float
  -> dims:int iarray
  -> t
  -> Value.t

(** Gaussian initializer with variance [2 / (fan_in + fan_out)]. *)
val xavier_normal : ?type_:Type.Precision.t -> fan_in:int -> fan_out:int -> t -> Value.t

(** A boolean tensor with [true] denoting a kept activation. [rate] is the probability of
    dropping an activation and must satisfy [0 <= rate < 1]. *)
val dropout_mask : rate:float -> dims:int iarray -> t -> Value.t

(** Inverted dropout for training. Pass the same [rate] as for [dropout_mask]. Accepts a
    boolean mask of the same shape, including a runtime input to a JIT. Skip the function
    entirely for inference. *)
val%fox dropout
  :  rate:(float[@static])
  -> mask:(Value.t[@shape dims])
  -> (Value.t[@shape dims])
  -> (Value.t[@shape dims])
