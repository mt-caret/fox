open! Core
open! Effect
open! Effect.Deep

type _ Effect.t += Op : Value0.t Op.t -> Value0.t t

(** Runs [f], interpreting each [Op] effect it performs with [handle]. If [handle] raises,
    the exception is raised at the operation's call site in [f]. *)
val handle : f:(unit -> 'a) -> handle:(Value0.t Op.t -> Value0.t) -> 'a
