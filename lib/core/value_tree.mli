open! Core

type t [@@deriving sexp_of]

val node : t String.Map.t -> t
val pair : t -> t -> t
val of_option : t option -> t
val to_option_exn : t -> t option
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
  val flatten : t -> Shape.t list
end

val to_def : t -> Def.t
val flatten : t -> Value0.t list
val unflatten : Value0.t list -> def:Def.t -> t
