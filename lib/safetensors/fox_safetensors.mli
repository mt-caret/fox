(** Exchange named CPU tensors in a single SafeTensors file. Supports F64, F32, BF16, I64
    and BOOL, including scalars and empty tensors. All dimensions and byte ranges are
    checked before reading any tensor. The file must remain unchanged until the call
    returns. No file handles or mapped views escape. *)

open! Core
open! Fox_core

type 'a contents =
  { metadata : string String.Map.t
  ; tensors : 'a
  }

type t = Tensor.t String.Map.t contents

(** Read each tensor in file order. [f] receives independent storage that it may keep. The
    input closes on success or error. A payload or callback error can occur after earlier
    callbacks have run. [max_bytes] limits the size of the entire file in bytes. Use it to
    bound input sizes before processing untrusted files. *)
val fold
  :  ?max_bytes:int
  -> string
  -> init:'a
  -> f:('a -> name:string -> Tensor.t -> 'a)
  -> 'a contents Or_error.t

(** Load all tensors into memory, keyed by their names. The same [max_bytes] limit applies
    as in [fold]. *)
val load : ?max_bytes:int -> string -> t Or_error.t

val load_exn : ?max_bytes:int -> string -> t

(** [save ~path t] writes host tensors in decreasing element width, then name order. Names
    and metadata must be UTF-8. The tensor name [__metadata__] is reserved. Do not mutate
    tensor storage during the call. The writer buffers the header and streams the payload
    in bounded chunks, preserving all bits including BF16 NaNs. It syncs the temporary
    file before atomically replacing [path]. Replacements keep existing permissions. New
    files use [0o666] subject to the process umask. The parent directory is synced after
    rename. If this last sync fails, the new weights are already visible. *)
val save : path:string -> t -> unit Or_error.t

val save_exn : path:string -> t -> unit
