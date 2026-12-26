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

(** One-hot Float32 targets from Int64 class IDs. The final dimension indexes classes. A
    label of [-1L] masks a row out of both loss and accuracy. *)
val labels : classes:int -> Tensor.t -> Value.t

(** Mean cross-entropy over unmasked rows. Takes unnormalized logits. *)
val%fox cross_entropy
  :  (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape []])

(** Top-one accuracy on the host, breaking ties by the lowest class ID. *)
val accuracy : Value.t -> targets:Value.t -> float
