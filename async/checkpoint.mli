(** Write a consistent training step in the [Fox_checkpoint] format. *)

open! Core
open! Ox
open! Async
open! Fox_core

(** Snapshot the tree on the scheduler, then download and write one leaf at a time on a
    worker. Device leaves are retained. Host storage is copied before [save] returns. The
    caller can release, donate or mutate the original values immediately.

    Only one asynchronous save can be outstanding. A second submission returns [Error]
    until the previous result is determined. Dropping a deferred does not cancel a save.
    Normal Async shutdown waits for the writer. *)
val save
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> step:int
  -> seed:int
  -> 'a
  -> unit Deferred.Or_error.t

val save_exn
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> step:int
  -> seed:int
  -> 'a
  -> unit Deferred.t
