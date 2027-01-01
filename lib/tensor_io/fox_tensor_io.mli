open! Core
open! Fox_core

type channel =
  | Read of In_channel.t
  | Write of Out_channel.t

val read_exact : In_channel.t -> Bytes.t -> len:int -> unit

(** Read or write a complete CPU tensor as contiguous little-endian elements. Supply at
    least eight bytes of scratch space. A read mutates its freshly allocated destination. *)
val transfer : channel -> Bytes.t -> Tensor.t -> unit
