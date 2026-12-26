open! Core
open! Fox_core

type t = private
  { ids : int array
  ; split : int
  ; chars : char array
  ; encode : int Char.Map.t
  }

val load : unit -> t
val batch_size : int

(** Return paired input and next-token IDs. A given seed and step always select the same
    windows, including after resuming a checkpoint. *)
val train : t -> step:int -> seed:int -> Value.t * Value.t

val validation : t -> batch_index:int -> Value.t * Value.t
