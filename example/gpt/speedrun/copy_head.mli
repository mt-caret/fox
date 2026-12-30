(** A learned distribution over the visible tokens of a sequence. *)
open! Core

open! Ox
open! Fox_core

type t [@@deriving fox]

val create : width:int -> depth:int -> seed:int -> t

(** Score [observed] using attention over [inputs]. Position [t] includes the input at [t]
    and excludes anything before the last GPT-2 document boundary. The labels never enter
    the attention weights. *)
val%fox probability
  :  bf16:(bool[@static])
  -> inputs:(Value.t[@shape [ batch; time ]])
  -> observed:(Value.t[@shape [ batch; time ]])
  -> t
  -> (Value.t[@shape [ batch; time; width ]])
  -> (Value.t[@shape [ batch; time ]])

(** Subtract this from the ordinary sparse loss. [targets] indexes the current classifier
    and excludes its final class, which holds the copy logit. For online loss pass the
    same raw Bfloat16 scores as the sparse kernel. Otherwise pass the Float32 scores after
    bounding them. *)
val%fox bonus
  :  online:(bool[@static])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> probability:(Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; classes ]])
  -> (Value.t[@shape []])
