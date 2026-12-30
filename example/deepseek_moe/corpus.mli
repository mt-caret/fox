open! Core
open! Fox_core

(** Read the first [batch_size * context + 1] IDs for repeated same-batch updates. *)
val first : batch_size:int -> path:string -> config:Model.Config.t -> Value.t

(** Split the token stream 90/10 before making consecutive windows. Each window holds one
    input sequence and its final target. Discard incomplete training batches. Return every
    complete validation window separately, regardless of the training batch size. *)
val epoch
  :  batch_size:int
  -> path:string
  -> config:Model.Config.t
  -> training:Value.t iarray * validation:Value.t iarray
