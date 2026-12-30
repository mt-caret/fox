(** Load the examples' datasets on demand. Files are cached under [$XDG_CACHE_HOME/fox]
    (default [~/.cache/fox]) and verified against pinned SHA-256 digests before use.
    Requires [curl], [sha256sum], [gzip] and [tar]. *)

open! Core

(** The complete Tiny Shakespeare text, including line breaks. *)
val shakespeare : unit -> string

type digit =
  { label : int
  ; samples : float array
  ; validation : bool
  }

(** Free Spoken Digit Dataset recordings in archive order. Each sample is a mono 8 kHz
    amplitude in [-1, 1]. Recording indices 0 through 4 are held out for validation for
    every speaker and digit. *)
val digits : unit -> digit list

type mnist =
  { train_images : string
  ; train_labels : string
  ; test_images : string
  ; test_labels : string
  }

(** MNIST bytes without IDX headers. Each image occupies 784 consecutive bytes in
    row-major order and each label occupies one byte. *)
val mnist : unit -> mnist

(** The complete [cora.content] and [cora.cites] files. *)
val cora : unit -> content:string * cites:string

(** Number of available training shards in the pinned FineWeb 10B GPT-2 dataset. *)
val fineweb_train_shards : int

(** Local path to one file including its header. Index zero is for validation. Training
    indices start at one. Each download is about 200 MB, except for the shorter last file. *)
val fineweb_shard : index:int -> string
