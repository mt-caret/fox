open! Core

type t = { run : 'a. f:(unit -> 'a) -> 'a }
type _ Effect.t += Current : t Effect.t

val bind : 'a option ref -> create:(unit -> 'a) -> t
val current : unit -> t
val restore : int Expr.Var.Map.t -> Expr.Var.t -> f:(unit -> 'a) -> 'a
