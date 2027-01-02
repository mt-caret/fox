(** A learned distribution over the visible tokens of a sequence. *)
open! Core

open! Ox
open! Fox_core

type t [@@deriving fox]

val create : width:int -> depth:int -> seed:int -> t

module Window : sig
  type t =
    | Row
    | Pairs
    | Tail of
        { length : int
        ; groups : int
        }
  [@@deriving sexp_of]

  (** [sample_groups] is one when classifying the full vocabulary. A [Tail] keeps its
      configured group boundaries during those steps and at validation. *)
  val check : t -> batch:int -> time:int -> sample_groups:int -> unit

  (** Check the validation shape and return the size of the first contiguous copy window.
      This is a whole group for [Tail], since adjacent rows overlap. *)
  val initial_rows : t -> batch:int -> time:int -> int
end

(** Score [observed] using attention over [inputs]. Position [t] includes the input at [t]
    and excludes anything before the last GPT-2 document boundary. The labels never enter
    the attention weights. [Pairs] joins adjacent rows in disjoint pairs. [Tail] also lets
    each row after the first in each group attend to the last [length] inputs of the
    previous row. In both cases consecutive rows must be adjacent in the stream. *)
val%fox probability
  :  window:(Window.t[@static])
  -> bf16:(bool[@static])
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

(** The same correction before averaging. *)
val%fox bonus_per_token
  :  online:(bool[@static])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> probability:(Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; classes ]])
  -> (Value.t[@shape [ batch; time ]])

(** Combine the first target and the gate into one weighted loss. Use only for first-order
    training. This holds the posterior over the two predictions fixed during
    differentiation.

    Use [online:true] for the original Bfloat16 projection. For an adjusted denominator,
    use [online:false] and pass that projection as [raw] alongside the adjusted Float32
    logits. Both the primary target and the final gate must have zero log correction.

    With [online:false] and no [raw], Float32 logits may be uncapped. At zero copy mass,
    the pointer gradient uses the one-sided derivative unless the exponential overflows
    Float32, in which case it is zero. *)
val%fox joint_loss
  :  online:(bool[@static])
  -> ?raw:(Value.t[@shape [ batch; time; classes ]])
  -> probability:(Value.t[@shape [ batch; time ]])
  -> labels:(Value.t[@shape [ batch; time; n ]])
  -> weights:(Value.t[@shape [ batch; time; n ]])
  -> (Value.t[@shape [ batch; time; classes ]])
  -> (Value.t[@shape []])

(** [joint_loss] for classifier groups made from consecutive whole sequences.
    [probability] stays in sequence order, with the same total number of tokens as the
    grouped logits. *)
val%fox grouped_joint_loss
  :  online:(bool[@static])
  -> ?raw:(Value.t[@shape [ groups; rows; classes ]])
  -> probability:(Value.t[@shape [ batch; time ]])
  -> labels:(Value.t[@shape [ groups; rows; n ]])
  -> weights:(Value.t[@shape [ groups; rows; n ]])
  -> (Value.t[@shape [ groups; rows; classes ]])
  -> (Value.t[@shape []])
