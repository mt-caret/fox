open! Core
open! Fox_core

type t = private
  { ids : int array
  ; split : int
  ; chars : char array
  ; encode : int Char.Map.t
  }

val of_string : string -> t
val load : ?data:string -> unit -> t
val check_prompt_exn : t -> string -> unit

(** Encode the latest context of a validated prompt and select its last real token. *)
val generation_input : t -> Buffer.t -> ids:Value.t * position:Value.t

val batch_size : int

(** Each row holds a context and its next token. A given seed and step always select the
    same windows, including after resuming a checkpoint. *)
val train : t -> step:int -> seed:int -> Value.t

val validation : t -> batch_index:int -> Value.t
