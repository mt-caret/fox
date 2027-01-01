(** Binary snapshots of parameter or optimizer trees. The format stores named tree
    structure, dimensions, element types and row-major tensor data, plus a completed step
    count and a seed for deriving fresh random keys. *)

open! Core
open! Fox_core

(** Download device leaves on demand without consuming them. Sync the file before
    atomically replacing [path]. Replacements keep the previous file's access permissions.
    New files use [0o666] subject to the process umask. *)
val save
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> step:int
  -> seed:int
  -> 'a
  -> unit

(** [load (module State) ~path ~like] returns [(~step, ~seed, ~state)] with fresh CPU
    tensors. [like] supplies the expected structure and shapes. Its contents are not read.
    Errors include [path] and identify incompatible, truncated or overlong files. *)
val load
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> like:'a
  -> (step:int * seed:int * state:'a) Or_error.t

(** As [load], with an expected tree definition instead of a populated template. For
    instance, pass [out_tree_def] from tracing the state initializer. Use a trusted
    definition that describes the tree returned by the supplied module. The file's field
    names, dimensions and element types are checked before allocating payload tensors. An
    error is also returned if decoding changes the tree definition. *)
val load_from_def
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> def:Value_tree.Def.t
  -> (step:int * seed:int * state:'a) Or_error.t

(** Like [load], raising on error. *)
val load_exn
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> like:'a
  -> step:int * seed:int * state:'a
