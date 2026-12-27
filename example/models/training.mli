(** A classification or next-token prediction task. *)

open! Core
open! Fox_core

type 'a t =
  { forward : params:Layers.params -> ('a -> Value.t) Fox.Fn.t
  ; train : int -> inputs:'a * targets:Value.t
  ; validation : inputs:'a * targets:Value.t
  ; steps : int
  ; learning_rate : float
  }

(** Validate Int64 class IDs and retain their original shape. A label of [-1L] masks a row
    out of both loss and accuracy. *)
val labels : classes:int -> Tensor.t -> Value.t

val%fox sparse_loss
  :  targets:(Value.t[@shape prefix])
  -> (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape []])

val%fox sparse_accuracy
  :  targets:(Value.t[@shape prefix])
  -> (Value.t[@shape prefix @ [ classes ]])
  -> (Value.t[@shape []])
