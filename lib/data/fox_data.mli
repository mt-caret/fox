(** Deterministic next-token windows over one ordered stream of uint16 shards. *)

open! Core
open! Fox_core

type format =
  | Uint16_le
  | Fineweb

(** [payload_exn ~file] validates the file layout and returns a little-endian uint16 view,
    skipping the 1 KiB header for [Fineweb]. [file] is for diagnostics. *)
val payload_exn : format:format -> file:string -> Bigstring.t -> Bigstring.t

(** Map a file and return its payload. The file descriptor closes immediately. Keep the
    file unchanged while any reader can access the mapping. *)
val map_file : format:format -> string -> Bigstring.t Or_error.t

val map_file_exn : format:format -> string -> Bigstring.t

type t

type split =
  [ `Train
  | `Validation
  ]
[@@deriving sexp_of]

type order =
  | Sequential
  | Random of { seed : int }

(** Concatenate the payloads in order. Shards can differ in size and a row can cross shard
    boundaries. Do not modify the payloads while the reader is in use.

    [batch_size] counts global rows, divided equally into contiguous slices for [replicas]
    (default 1). [replica] is the zero-based slice to return (default 0). Each row
    contains [context] inputs followed by the final next-token target. IDs are checked
    against [vocabulary] (default 65536) as the rows are read.

    [Sequential] advances by [context] tokens per row, with no wrap or partial global
    batches. [Random] samples starts uniformly with replacement using [Splittable_random]
    keyed by seed, split and global microbatch number. *)
val create_exn
  :  ?replicas:int
  -> ?replica:int
  -> ?vocabulary:int
  -> batch_size:int
  -> context:int
  -> order:order
  -> split:split
  -> Bigstring.t iarray
  -> t

(** Number of complete global microbatches, or [None] for [Random]. *)
val steps : t -> int option

(** Bytes of Int64 tensor payload in one local microbatch, including the final target per
    row. Excludes mappings, allocation overhead and any caller copies. *)
val batch_bytes : t -> int

type batch = private
  { step : int
  ; next_step : int
  ; windows : Value.t
  }

(** [read t ~step ~count] reads [count] consecutive global microbatches (default 1),
    starting at the zero-based [step]. [windows] is a new host Int64 tensor of shape
    [[count * (batch_size / replicas); context + 1]], in microbatch order.

    Reads never advance hidden state. After applying the entire batch, checkpoint
    [next_step] with your state. Resume with that [step], the same ordered payloads, seed,
    split, context and global batch size. Changing the number of replicas repartitions the
    same global rows. *)
val read : ?count:int -> t -> step:int -> batch Or_error.t

val read_exn : ?count:int -> t -> step:int -> batch
