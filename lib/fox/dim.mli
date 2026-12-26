open! Core

(** Variables are bound by bare occurrences on input axes. Arithmetic is evaluated once
    those bindings are known. *)
type t =
  | Const of int
  | Var of string
  | Add of t * t
  | Sub of t * t
  | Mul of t * t
  | Div of t * t
  | Mod of t * t
[@@deriving sexp_of]

val var : string -> t
val const : int -> t
val eval : t -> bindings:int String.Table.t -> int
