open! Core

type policy =
  [ `Recompute
  | `Save_products
  ]

type label =
  { id : int
  ; policy : policy
  }

type t = { run : 'a. f:(unit -> 'a) -> 'a }
type _ Effect.t += Current : policy -> t Effect.t

val bind : 'a option ref -> create:(unit -> 'a) -> t
val current : policy:policy -> t
val restore : label Expr.Var.Map.t -> Expr.Var.t -> f:(unit -> 'a) -> 'a
