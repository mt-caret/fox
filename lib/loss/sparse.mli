(** Classification with Int64 labels instead of one-hot targets. *)

open! Core
open! Fox_core

(** Smoothly bound Bfloat16 logits in a CPU or CUDA jit. With a positive normal Bfloat16
    limit [c], compute [x c / sqrt(x² + c²)] in Float32 and round to Bfloat16. The slope
    at zero is one. *)
val%fox soft_cap
  :  limit:(float[@static])
  -> (Value.t[@shape dims])
  -> (Value.t[@shape dims])

(** Compute Float32 log probabilities from nonempty Bfloat16 logits in a CUDA jit.
    Normalize the last axis with one pass over each row for the maximum and scaled sum of
    exponentials. The gradient with respect to the logits is Bfloat16. *)
val%fox online_log_softmax
  :  (Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape rows @ [ classes ]])

(** For logits of shape [...; classes] and labels of shape [...], compute the mean
    negative log probability of the target classes. [ignore_index] excludes rows from both
    the numerator and the count. Ignored rows have zero gradient even when their logits
    are nonfinite. An empty or fully masked batch has zero loss and gradient. Other
    out-of-range labels raise as in gather. *)
val%fox cross_entropy
  :  ?ignore_index:(int[@static])
  -> (unit[@static])
  -> targets:(Value.t[@shape rows])
  -> (Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape []])

(** [online_cross_entropy] is equivalent to [cross_entropy] on logits widened from
    Bfloat16 to Float32, up to reduction order. A CUDA jit reads each row once to compute
    its maximum and scaled sum of exponentials. The loss is Float32 and gradients with
    respect to the logits are Bfloat16. Label checks and [ignore_index] are the same as
    for [cross_entropy]. For up to 65,536 classes, reverse mode can compute the selected
    log probabilities and the gradient together when the incoming cotangent is independent
    of those probabilities. The gradient can reuse a matrix product's temporary buffer
    when only this loss consumes the logits. Input buffers remain subject to the caller's
    usual donation policy. Logits may span more than 2^31 elements. The row count and the
    class count rounded up to a multiple of 4096 must each fit in a signed 32-bit integer.

    [~soft_cap:c] replaces each unmasked logit [x] with [x c / sqrt(x² + c²)] before
    normalization. It uses Float32 intermediates, then rounds to Bfloat16. The bound [c]
    must lie in the positive normal Bfloat16 range. The slope at zero is one. *)
val%fox online_cross_entropy
  :  ?soft_cap:(float[@static])
  -> ?ignore_index:(int[@static])
  -> (unit[@static])
  -> targets:(Value.t[@shape rows])
  -> (Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape []])

(** Average over rows of the weighted sum of negative log probabilities. Targets are Int64
    class indices. Repeated indices contribute all their weights. Weights are not
    normalized. For an absent target, supply a valid index and weight zero.

    By default weights and logits have the same precision. [~online:true] requires a CUDA
    jit and Bfloat16 logits and uses Float32 weights and result. With the [soft_cap] of
    [online_cross_entropy] between [2^-63] and [20], the online CUDA pullback can fuse up
    to four choices per row. *)
val%fox weighted_cross_entropy
  :  ?online:(bool[@static])
  -> ?soft_cap:(float[@static])
  -> (unit[@static])
  -> targets:(Value.t[@shape rows @ [ choices ]])
  -> weights:(Value.t[@shape rows @ [ choices ]])
  -> (Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape []])

(** Fraction of unmasked labels matching the first maximal class. Returns a scalar of the
    logits' precision, or zero if there are no unmasked examples. Out-of-range labels
    count as incorrect unless ignored. *)
val%fox accuracy
  :  ?ignore_index:(int[@static])
  -> (unit[@static])
  -> targets:(Value.t[@shape rows])
  -> (Value.t[@shape rows @ [ classes ]])
  -> (Value.t[@shape []])
