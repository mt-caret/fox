(** Submit waits and copies from the Async scheduler. A device operation retains its input
    before returning, even when all workers are busy. The original value can be released
    or donated immediately. A pending read can prevent in-place reuse.

    Dropping a deferred does not cancel the operation. Bound outstanding submissions to
    limit retained device memory. [Fox_jit] calls compile and submit work on the calling
    thread. With [~dispatch:`Async], device execution can continue after submission. Host
    results and runtime checks still wait for completion. *)

open! Core
open! Ox
open! Async
open! Fox_core
module Checkpoint = Checkpoint
module Data = Data

(** Wait for the producer without downloading. Host values are ready immediately. *)
val ready : Value.t -> unit Deferred.Or_error.t

val ready_exn : Value.t -> unit Deferred.t

(** Download a fresh tensor. As with [Value.to_tensor_exn], an existing host tensor is
    returned as is. *)
val to_tensor : Value.t -> Tensor.t Deferred.Or_error.t

val to_tensor_exn : Value.t -> Tensor.t Deferred.t
