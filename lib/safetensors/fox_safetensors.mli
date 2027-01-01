(** Read named CPU tensors from a single SafeTensors file. Supports F64, F32, BF16, I64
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
