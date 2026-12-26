(** Binary snapshots of parameter or optimizer trees. The format stores named tree
    structure, dimensions, element types and row-major tensor data, plus a completed step
    count and a seed for deriving fresh random keys. *)

open! Core
open! Fox_core

(** Download device leaves on demand and replace [path] atomically. Does not consume input
    values. *)
val save
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> step:int
  -> seed:int
  -> 'a
  -> unit

(** [load (module State) ~path ~like] returns [(step, seed, state)] with fresh CPU
    tensors. [like] supplies the expected structure and shapes. Its contents are not read.
    Rejects incompatible, truncated or overlong files. *)
val load
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> like:'a
  -> int * int * 'a
