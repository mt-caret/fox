open! Core
open! Fox_core

(** Read the first [context + 1] IDs for repeated same-batch updates. *)
val first : path:string -> config:Model.Config.t -> Value.t

(** Split the token stream 90/10 before making consecutive windows. Each window holds one
    input sequence and its final target. Only complete windows are returned. *)
val epoch
  :  path:string
  -> config:Model.Config.t
  -> training:Value.t iarray * validation:Value.t iarray
