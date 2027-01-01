(** Binary snapshots of parameter or optimizer trees. The format stores named tree
    structure, dimensions, element types and row-major tensor data, plus a completed step
    count and a seed for deriving fresh random keys. *)

open! Core
open! Fox_core

(** Download device leaves on demand without consuming them. Sync the file before
    atomically replacing [path]. Replacements keep the previous file's access permissions.
    New files use [0o666] subject to the process umask. Sync the parent directory after
    rename. If this last sync fails, the new checkpoint is already visible. *)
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

(** Like [load], raising on error. *)
val load_exn
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> like:'a
  -> step:int * seed:int * state:'a
