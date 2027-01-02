(** Vary the number of microbatches and the rate multiplier without changing the sequence
    length, microbatch size, validation stream or optimizer clock. *)

open! Core
open! Ox

module Stage : sig
  type t

  (** A one-based starting update, a microbatch count and an optional learning rate
      multiplier, separated by commas. The default multiplier is one. *)
  val of_string : string -> t
end

type t =
  { first_microbatch : int
  ; count : int
  ; rate_scale : float
  }
[@@deriving sexp_of]

(** One entry per update. Stages must be in increasing order and start after the first
    update, which uses [initial_count] and a multiplier of one. *)
val create
  :  initial_count:int
  -> steps:int
  -> schedule_steps:int
  -> Stage.t list
  -> t iarray
