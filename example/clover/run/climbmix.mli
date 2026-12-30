(** Sampling from pretokenized ClimbMix and a small periodic stream for smoke tests. *)

open! Core
open! Ox
open! Fox_core

type t

(** Map [train.bin] and [val.bin] as independent flat sequences of little-endian uint16
    TokenMonster IDs. Keep both files unchanged while they are mapped. Sampling checks
    every token it reads against the 32,000-entry vocabulary. *)
val load : directory:string -> t

val synthetic : vocabulary:int -> t
val vocabulary : t -> int
val length : t -> split:[ `Train | `Validation ] -> int

(** Create a stateful sampler for a global replica. [skip] counts complete windows already
    consumed on this replica. Each call returns an Int64 tensor of shape
    [[batch_size; context + 1]], including the final next-token label. *)
val sampler
  :  t
  -> split:[ `Train | `Validation ]
  -> context:int
  -> replica:int
  -> seed:int
  -> skip:int
  -> batch_size:int
  -> Value.t
