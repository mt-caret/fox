open! Core

module Scan : sig
  type t =
    { steps : int
    ; reverse : bool
    ; init : Value.t list
    ; inputs : Value.t list
    ; step :
        carry:Value.t list
        -> input:Value.t list
        -> carry:Value.t list * output:Value.t list
    }

  type result = carry:Value.t list * outputs:Value.t list

  val prepend : int -> Shape.t -> Shape.t
  val steps : Value.t -> int
  val shapes : t -> Shape.t list
  val step : t -> Value.t list -> Value.t list
end

module Cond : sig
  type t =
    { predicate : Value.t
    ; inputs : Value.t list
    ; on_true : Value.t list -> Value.t list
    ; on_false : Value.t list -> Value.t list
    }
end

val cond : Cond.t -> Value.t list
val scan : Scan.t -> Scan.result

val handler
  :  scan:(Scan.t -> Scan.result)
  -> cond:(Cond.t -> Value.t list)
  -> 'a Effect.Deep.effect_handler

val handle
  :  f:(unit -> 'a)
  -> scan:(Scan.t -> Scan.result)
  -> cond:(Cond.t -> Value.t list)
  -> 'a

(** Forward a region through a transformation that wraps primal values, reinstalling its
    primitive handler inside each body. *)
val forwarding
  :  wrap:(Value.t -> Value.t)
  -> unwrap:(Value.t -> Value.t)
  -> handle:
       (Value.t list Effect.Deep.effect_handler
        -> f:(unit -> Value.t list)
        -> Value.t list)
  -> 'a Effect.Deep.effect_handler

(** Apply the flattened argument and capture conventions of a staged region. *)
val call_cond
  :  inputs:int
  -> true_captures:int
  -> on_true:(Value.t list -> Value.t list)
  -> on_false:(Value.t list -> Value.t list)
  -> Value.t list
  -> Value.t list

val call_scan
  :  steps:int
  -> reverse:bool
  -> carry:int
  -> items:int
  -> body:(Value.t list -> Value.t list)
  -> Value.t list
  -> Value.t list
