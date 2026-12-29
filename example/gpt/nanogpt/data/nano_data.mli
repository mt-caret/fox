(** Host-side data for nanoGPT. *)

open! Core
open! Fox_core

type t

(** Use nanoGPT's sorted alphabet over the complete Tiny Shakespeare text and hold out its
    final 10% for validation. Uses the shared [fox_datasets] cache. *)
val load_shakespeare : unit -> t

val vocabulary : t -> int
val length : t -> split:[ `Train | `Validation ] -> int

(** Draw [batch_size] independent windows with replacement. The returned Int64 tensor has
    shape [[batch_size; context + 1]]. Consecutive columns provide the inputs and
    next-token labels in a single upload. A given [seed], [step] and [split] always
    reproduce the same windows. *)
val batch
  :  t
  -> split:[ `Train | `Validation ]
  -> batch_size:int
  -> context:int
  -> seed:int
  -> step:int
  -> Value.t
