open! Core

type t [@@deriving sexp_of]

val node : t String.Map.t -> t
val pair : t -> t -> t
val to_pair : t -> (first:t * second:t) option
val of_option : t option -> t
val to_option_exn : t -> t option

(** Look up a named child, returning [None] for a leaf or an absent field. *)
val find : t -> string -> t option

val get_exn : t -> string -> t

(** Number of immediate children, for example the blocks in a variable-depth model. Raises
    on a leaf. *)
val num_children_exn : t -> int

val of_value : Value0.t -> t
val to_value_exn : t -> Value0.t

module Def : sig
  type t [@@deriving sexp_of, compare]

  include Hashable.S with type t := t

  (** [leaf ~dims] describes a float tensor. *)
  val leaf : dims:int iarray -> t

  val leaf_of_shape : Shape.t -> t
  val node : t String.Map.t -> t
  val pair : t -> t -> t
  val get_exn : t -> string -> t
  val length : t -> int
  val map : t -> f:(Shape.t -> Shape.t) -> t
  val flatten : t -> Shape.t list
end

val to_def : t -> Def.t

(** Apply [f] to each tensor, retaining the node names and tree structure. *)
val map : t -> f:(Value0.t -> Value0.t) -> t

(** Visit leaves in depth-first order, sorting siblings by name. *)
val flatten : t -> Value0.t list

(** Rebuild a tree from the order used by [flatten], checking the shape and type of every
    tensor. *)
val unflatten : Value0.t list -> def:Def.t -> t
