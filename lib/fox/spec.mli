open! Core
open! Fox_core

module Schema : sig
  type t =
    | Any
    | Tensor of Dim.t list option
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
val tensor : Dim.t list -> Value.t t
val scalar : Value.t t
val pair : 'a t -> 'b t -> ('a * 'b) t
val triple : 'a t -> 'b t -> 'c t -> ('a * 'b * 'c) t
val tree_of_t : 'a t -> 'a -> Value_tree.t
val t_of_tree : 'a t -> Value_tree.t -> 'a

(** Helpers used by [@@deriving fox]. *)
val node : (string * Value_tree.t) list -> Value_tree.t

val field : 'a t -> Value_tree.t -> string -> 'a

type (_, _) wrt =
  | All : ('a, 'a) wrt
  | Fst : ('a * 'b, 'a) wrt
  | Snd : ('a * 'b, 'b) wrt
  | First : ('a * 'b * 'c, 'a) wrt
  | Second : ('a * 'b * 'c, 'b) wrt
  | Third : ('a * 'b * 'c, 'c) wrt

val select : 'a t -> ('a, 'b) wrt -> 'b t * ('a -> 'b) * ('a -> 'b -> 'a)
val check_input : 'a t -> 'a -> int String.Table.t
val check_output : 'a t -> 'a -> bindings:int String.Table.t -> unit
