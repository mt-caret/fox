open! Core
open! Fox_core

type channel =
  | Read of In_channel.t
  | Write of Out_channel.t

(** Write to a temporary file in the destination directory, sync it and atomically replace
    [path] if [f] succeeds. Keep existing file permissions on replacement. A subsequent
    directory sync failure is reported even though the replacement is visible. *)
val with_atomic_output : path:string -> f:(Out_channel.t -> unit) -> unit

val read_exact : In_channel.t -> Bytes.t -> len:int -> unit

(** Read or write a complete CPU tensor as contiguous little-endian elements. Supply at
    least eight bytes of scratch space. A read mutates its freshly allocated destination. *)
val transfer : channel -> Bytes.t -> Tensor.t -> unit
