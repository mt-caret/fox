(** One-device, row-sparse signed bigram and trigram embeddings. Use each table from a
    single caller at a time. *)
open! Core

open! Ox
open! Fox_core

type t
type prepared

module Host_config : sig
  type t

  (** [threads] includes the caller. [prefer_huge_pages] asks Linux to use transparent
      huge pages for the weights where possible. *)
  val create : threads:int -> prefer_huge_pages:bool -> t

  (** A single thread with the Linux page hint. *)
  val default : t
end

(** Store [width] coordinates per row. For a narrower table, reuse the corresponding
    prefix of each sign vector from the [model_width] table. With [host:(Some config)],
    store the full table in host memory. The most recent update stays on the device until
    the next update or [wait]. Lookups see its new weights and optimizer state
    immediately.

    [staging_rows] offers a second, smaller shape for the list of distinct rows. Use it
    when all the rows fit. Otherwise retain the full two slots per target. The count must
    be positive. *)
val create
  :  client:Openxla.Client.t
  -> host:Host_config.t option
  -> staging_rows:int option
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
    learning rate must be finite and nonnegative. *)
val update_table : prepared -> step:int -> rate:float -> f:(Value.t -> Value.t) -> unit

(** Finish the latest update, including any pending write to the host table. A deferred
    device error can surface here or at the next lookup or update. *)
val wait : t -> unit

(** Discard the table, including prefetched embeddings and any pending update. *)
val release : t -> unit
