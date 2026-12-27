(** A classification or next-token prediction task. *)

open! Core
open! Fox_core

type 'a t =
  { forward : params:Layers.params -> 'a -> Value.t
  ; train : int -> 'a * Value.t
  ; validation : 'a * Value.t
  ; steps : int
  ; learning_rate : float
  }

(** Validate Int64 class IDs and retain their original shape. A label of [-1L] masks a row
    out of both loss and accuracy. *)
val labels : classes:int -> Tensor.t -> Value.t

val%fox sparse_loss
  :  (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape prefix])
  -> (Value.t[@shape []])

val%fox sparse_accuracy
  :  (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape prefix])
  -> (Value.t[@shape []])

(** Mean cross-entropy for the dense MNIST targets. *)
val%fox cross_entropy
  :  (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape []])

(** Top-one accuracy on the host, breaking ties by the lowest class ID. *)
val accuracy : Value.t -> targets:Value.t -> float
