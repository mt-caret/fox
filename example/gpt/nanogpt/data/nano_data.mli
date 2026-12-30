(** Host-side data for nanoGPT. *)

open! Core
open! Ox
open! Fox_core

type t

(** Use nanoGPT's sorted alphabet over the complete Tiny Shakespeare text and hold out its
    final 10% for validation. Uses the shared [fox_datasets] cache. *)
val load_shakespeare : unit -> t

(** Map nanoGPT's headerless [train.bin] and [val.bin] as little-endian 16-bit GPT-2
    tokens. Keep the files unchanged while the dataset is in use. Token IDs are checked
    when sampled, so startup does not scan the corpus. [vocabulary] returns 50,304,
    including nanoGPT's padding for the output projection. *)
val load_tokens : directory:string -> t

(** Download and map the first [shards] training shards and the validation shard of
    FineWeb 10B. The files remain in the [fox_datasets] cache. Windows can cross training
    shard boundaries. *)
val load_fineweb : shards:int -> t

val vocabulary : t -> int
val length : t -> split:[ `Train | `Validation ] -> int

(** Return a view of the training shard containing zero-based [update] and the
    corresponding update number within that shard. The modded-nanoGPT loader skips the
    tail of each file unless it contains strictly more than [targets_per_update + 1]
    tokens. Count targets across all replicas and microbatches. Validation data is
    unchanged. *)
val training_shard : t -> targets_per_update:int -> update:int -> t * int

(** Plan whole updates when the accumulation count changes. Each result gives the training
    shard and zero-based first microbatch for that update. A tail that cannot fit the
    entire next update is skipped. [targets_per_microbatch] includes all replicas. *)
val training_plan
  :  t
  -> targets_per_microbatch:int
  -> counts:int iarray
  -> (data:t * step:int) iarray

(** Draw [batch_size] independent windows with replacement. The returned Int64 tensor has
    shape [[batch_size / replicas; context + 1]]. Consecutive columns provide the inputs
    and next-token labels in a single upload. A given [seed], [step] and [split] always
    reproduce the same windows. [replica] selects a contiguous, equal share of the global
    batch, numbered from zero. By default return the whole batch. With [count > 1],
    concatenate this shard of [count] consecutive batches starting at [step] along the row
    axis. This multiplies the number of rows by [count].

    With [~sequential:true], read consecutive windows starting at the zero-based global
    microbatch [step]. Each window's last target is the next window's first input. The
    seed is ignored. Reject a batch that would overrun the file. *)
val batch
  :  ?sequential:bool
  -> ?replicas:int
  -> ?replica:int
  -> ?count:int
  -> t
  -> split:[ `Train | `Validation ]
  -> batch_size:int
  -> context:int
  -> seed:int
  -> step:int
  -> Value.t
