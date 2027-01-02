open! Core
open! Fox_core

module Schema : sig
  type t =
    | Any
    | Tensor of Dim.t list option
    | Prefixed of
        { prefix : string
        ; suffix : Dim.t list
        }
    | Optional of t
    | Node of (string * t) list
    | Named of string * t
  [@@deriving sexp_of]
end

type 'a t
type 'a treeable = (module Treeable.S with type t = 'a)

val schema : 'a t -> Schema.t
val treeable : 'a t -> 'a treeable
val named : string -> 'a t -> 'a t
val tree : ?schema:Schema.t -> 'a treeable -> 'a t
val value : Value.t t

(** With [~prefix], the listed dimensions match the trailing axes and the name binds all
    preceding axes, possibly none. *)
val tensor : ?prefix:string -> Dim.t list -> Value.t t

val scalar : Value.t t

(** An empty node. A staged result as a whole needs at least one tensor. A [Fox.pmap_scan]
    step that only updates its carry can use [output:unit] to avoid storing per-step
    results. *)
val unit : unit t

(** [None] has no tensor leaves and binds no dimensions. [Some x] checks [x] using the
    supplied spec in the surrounding call's dimension environment. *)
val option : 'a t -> 'a option t

val pair : 'a t -> 'b t -> ('a * 'b) t
val triple : 'a t -> 'b t -> 'c t -> ('a * 'b * 'c) t
val tree_of_t : 'a t -> 'a -> Value_tree.t
val t_of_tree : 'a t -> Value_tree.t -> 'a

(** Change the representation of a tree with a pair of inverse functions. The PPX uses
    this for flat and labelled tuples. *)
val map : 'a t -> f:('a -> 'b) -> f_inverse:('b -> 'a) -> 'b t

(** Helpers used by [@@deriving fox]. *)
val node : (string * Value_tree.t) list -> Value_tree.t

(** Prepare the field positions once. The generated code supplies values in declaration
    order. Children of the value tree remain sorted by name. *)
val record : string list -> Value_tree.t iarray -> Value_tree.t

val field : 'a t -> Value_tree.t -> string -> 'a

(** Input axes and shape prefixes are bound afresh for each call. *)
type bindings

(** Run [check_requirements] after binding all input axes and before evaluating any
    computed input dimensions. *)
val check_input : ?check_requirements:(bindings -> unit) -> 'a t -> 'a -> bindings

val eval_dim : Dim.t -> bindings:bindings -> int
val check_output : 'a t -> 'a -> bindings:bindings -> unit
