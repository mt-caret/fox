(** Classification with Int64 labels instead of one-hot targets. *)

open! Core
open! Fox_core

(** For logits of shape [...; classes] and labels of shape [...], compute the mean
    negative log probability of the target classes. [ignore_index] excludes rows from both
    the numerator and the count. An empty or fully masked batch has zero loss and
    gradient. Other out-of-range labels raise as in gather. *)
val%fox cross_entropy
  :  ?ignore_index:(int[@static])
  -> (unit[@static])
  -> targets:(Value.t[@shape rows])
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
