(** One-device, row-sparse signed bigram and trigram embeddings. *)
open! Core

open! Ox
open! Fox_core

type t
type prepared

val create
  :  client:Openxla.Client.t
  -> rows_per_channel:int
  -> normal:string option
  -> width:int
  -> seed:int
  -> peak:float
  -> t

(** Hash the input prefix of each [count; batch; time + 1] window on the host. A prepared
    batch carries its owner and can safely precede updates to that table. *)
val prepare : t -> Tensor.t -> prepared

(** The embedding remains valid until the callback returns. The table cannot be used
    recursively. *)
val with_embedding : prepared -> f:(Value.t -> 'a) -> 'a

(** [f] consumes the signed embedding and returns its gradient. The table releases both
    buffers when the update is submitted. *)
val update_table : prepared -> step:int -> rate:float -> f:(Value.t -> Value.t) -> unit

val wait : t -> unit
val release : t -> unit
