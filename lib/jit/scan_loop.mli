(** Lower one scan to a fixed-trip-count XLA loop. The entry parameters are the initial
    carry, the input sequences and the captures, each in tree order. *)

open! Core
open! Fox_core

val prepend : int -> Shape.t -> Shape.t

(** [items] and [outputs] describe one step. [step] returns the flattened next carry
    followed by the output leaves, and an optional device check. The loop returns the
    final carry followed by the stacked outputs. It conjoins the checks from all
    iterations, leaving any cross-device check to the caller. An empty scan uses no
    captures and never calls [step]. Inside a larger program [arguments] supplies existing
    operands. [reverse] visits the last item first and writes results in input order. *)
val lower
  :  ?arguments:Openxla.Op.t list
  -> ?reverse:bool
  -> Openxla.Builder.t
  -> parameter:(Openxla.Builder.t -> index:int -> Shape.t -> Openxla.Op.t)
  -> steps:int
  -> carry:Shape.t list
  -> items:Shape.t list
  -> outputs:Shape.t list
  -> captures:Shape.t list
  -> step:
       (Openxla.Builder.t
        -> arguments:Openxla.Op.t list
        -> captures:Openxla.Op.t list
        -> Openxla.Op.t list * Device_check.t option)
  -> Openxla.Op.t list * Device_check.t option
