(** One-device, row-sparse signed bigram and trigram embeddings. Use each table from a
    single caller at a time. *)
open! Core

open! Ox
open! Fox_core

type t
type prepared

(** Store [width] coordinates per row. For a narrower table, reuse the corresponding
    prefix of each sign vector from the [model_width] table. With [host:true], store the
    full table in host memory. The most recent update stays on the device until the next
    update or [wait]. Lookups see its new weights and optimizer state immediately.
    [reserve_upload] also stages the optimizer scalars before the decoder runs and enables
    reservations for the next host read. *)
val create
  :  client:Openxla.Client.t
  -> host:bool
  -> reserve_upload:bool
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

(** Queue one device lookup. Retain the indices and signed embeddings until use. A host
    table also retains the compact rows needed for the update. Using a different batch or
    releasing the table discards the queued buffers. *)
val prefetch : prepared -> unit

(** The embedding remains valid until the callback returns. The table cannot be used
    recursively. *)
val with_embedding : prepared -> f:(Value.t -> 'a) -> 'a

(** [f] consumes the signed embedding and returns its gradient. The table releases both
    buffers when the update is submitted. Steps must increase strictly from 1 through
    [2^24], since the table stores each row's last active step in Float32. The effective
    learning rate must be finite and nonnegative. If [prefetch_next] is true and
    reservations are enabled, reserve space for another weight batch of this size before
    calling [f]. A different shape falls back to an ordinary upload. *)
val update_table
  :  ?prefetch_next:bool
  -> prepared
  -> step:int
  -> rate:float
  -> f:(Value.t -> Value.t)
  -> unit

(** Cancel any unused reservation and finish the latest update, including any pending
    write to the host table. A deferred device error can surface here or at the next
    lookup or update. *)
val wait : t -> unit

(** Discard the table, including prefetched embeddings and any pending update. *)
val release : t -> unit
