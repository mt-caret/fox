(** One validity output for the executed path. A single check uses a scalar predicate.
    With both checks active, the two predicates share one buffer and transfer. *)
open! Core

open! Fox_core
module X = Openxla.Op

type kind

type t =
  { kind : kind
  ; valid : X.t
  }

(** Both constructors require scalar predicates. *)
val indices : X.t -> t

val capacity : overflow:X.t -> t
val shape : kind -> Shape.t
val all : Openxla.Builder.t -> t list -> t option

(** Conditional arms need the same output shape. A check absent on one path succeeds on
    that path. *)
val common : on_true:t option -> on_false:t option -> kind option

val align : Openxla.Builder.t -> kind -> t option -> X.t

(** Append one optional validity buffer. Reduce across replicas after the entire
    computation, including all loop iterations. *)
val finish
  :  Openxla.Builder.t
  -> replicas:int
  -> outputs:X.t list
  -> shapes:Shape.t list
  -> t option
  -> outputs:X.t list * out_shapes:Shape.t list * check:kind option

val validate_exn : kind -> Tensor.t -> unit
