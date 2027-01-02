(** Reproducible sampling. Keys behave as immutable values. Reusing a key repeats the
    sample. Pass a fresh scalar [device_key] to the JIT each step to generate a new
    dropout mask on the device.

    [normal], [xavier_normal] and [dropout_mask] sample on the host. Calling them inside
    [jit] samples once per trace, so cache hits repeat the sample. For fresh host samples,
    generate them outside [jit] and pass them as arguments. *)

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

(** Derive a scalar Int64 tensor from a host key without advancing it. *)
val device_key : t -> Value.t

(** Split a scalar Int64 key inside the computation. The first two words of the parent's
    SplitMix64 stream become scalar Int64 keys for two independent draws. Split again for
    additional draws. *)
val%fox split_device_key
  :  (Value.t[@shape []])
  -> left:(Value.t[@shape []]) * right:(Value.t[@shape []])

(** Independent Gaussian entries. Defaults to a standard normal in float64. *)
val normal
  :  ?type_:Type.Precision.t
  -> ?mean:float
  -> ?std:float
  -> dims:int iarray
  -> t
  -> Value.t

(** Draw zero-mean Float32 Gaussian entries inside a computation. Reuse a jitted function
    with a different scalar Int64 key for each draw. This uses Box–Muller on two
    SplitMix64 streams, so samples differ from [normal] and the last bits may vary with
    the backend's math library. *)
val%fox normal_from_key
  :  std:(float[@static])
  -> dims:(int iarray[@static])
  -> (Value.t[@shape []])
  -> (Value.t[@fox.spec sample_spec dims])

(** Gaussian initializer with variance [2 / (fan_in + fan_out)]. *)
val xavier_normal : ?type_:Type.Precision.t -> fan_in:int -> fan_out:int -> t -> Value.t

(** A boolean tensor with [true] denoting a kept activation. [rate] is the probability of
    dropping an activation and must satisfy [0 <= rate < 1]. *)
val dropout_mask : rate:float -> dims:int iarray -> t -> Value.t

(** Generate a mask in the compiled computation from a scalar Int64 key. [true] keeps an
    activation. Eager, JIT and Torch use the same SplitMix64 stream, distinct from the
    host sampler [dropout_mask]. *)
val%fox dropout_mask_from_key
  :  rate:(float[@static])
  -> dims:(int iarray[@static])
  -> (Value.t[@shape []])
  -> (Value.t[@fox.spec sample_spec dims])

(** Inverted dropout for training. Pass the same [rate] as for [dropout_mask]. Accepts a
    boolean mask of the same shape, including a runtime input to a JIT. Skip the function
    entirely for inference. *)
val%fox dropout
  :  rate:(float[@static])
  -> mask:(Value.t[@shape dims])
  -> (Value.t[@shape dims])
  -> (Value.t[@shape dims])
