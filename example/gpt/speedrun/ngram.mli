(** One-device, row-sparse signed bigram and trigram embeddings. Use each table from a
    single caller at a time. *)
open! Core

open! Ox
open! Fox_core

type t
type prepared

(** Store [width] coordinates per row. For a narrower table, reuse the corresponding
    prefix of each sign vector from the [model_width] table. *)
val create
  :  client:Openxla.Client.t
  -> rows_per_channel:int
  -> normal:string option
  -> model_width:int
  -> width:int
  -> seed:int
  -> peak:float
  -> t

(** Hash the input prefix of each [count; batch; time + 1] window on the host. A prepared
    batch carries its owner and can safely precede updates to that table. *)
val prepare : t -> Tensor.t -> prepared

(** Queue one device lookup. Retain the indices and signed embeddings until use. The
    optimizer reads the weights and moments during the update. Using a different batch or
    releasing the table discards the queued buffers. *)
val prefetch : prepared -> unit

(** The embedding remains valid until the callback returns. The table cannot be used
    recursively. *)
val with_embedding : prepared -> f:(Value.t -> 'a) -> 'a

(** [f] consumes the signed embedding and returns its gradient. The table releases both
    buffers when the update is submitted. Steps must increase strictly from 1 through
    [2^24], since the table stores each row's last active step in Float32. The effective
    learning rate must be finite and nonnegative. *)
val update_table : prepared -> step:int -> rate:float -> f:(Value.t -> Value.t) -> unit

val wait : t -> unit
val release : t -> unit
