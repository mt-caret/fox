(** Async operations for consumers of [Openxla.Executable.run_donating_async].

    Submit work from the Async scheduler. A bounded set of helper threads waits for
    buffers and downloads. Compilation uses a separate queue. Normal Async shutdown drains
    both queues. Bound the number of submitted jobs at the call site to limit retained
    device memory. *)

open! Core
open! Ox
open! Async
open Openxla

(** [ready b] waits for the producer of [b] without copying its data.

    All buffer operations below retain [b] before returning. You may release the original
    immediately, even if you ignore the deferred. The additional owner can prevent reuse
    by donation until the worker finishes. *)
val ready : Buffer.t @ local -> unit Deferred.Or_error.t

val ready_exn : Buffer.t @ local -> unit Deferred.t

(** Copy to a fresh host array. The kind must match the buffer element type. *)
val to_bigarray
  :  Buffer.t @ local
  -> kind:('a, 'b) Bigarray.kind
  -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t Deferred.Or_error.t

val to_bigarray_exn
  :  Buffer.t @ local
  -> kind:('a, 'b) Bigarray.kind
  -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t Deferred.t

(** Copy the raw bit patterns of a Bfloat16 buffer. *)
val to_bf16_bits
  :  Buffer.t @ local
  -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t
       Deferred.Or_error.t

val to_bf16_bits_exn
  :  Buffer.t @ local
  -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t Deferred.t

(** Compile a completed computation as with [Executable.compile]. *)
val compile : Client.t -> Computation.t -> Executable.t Deferred.Or_error.t

val compile_exn : Client.t -> Computation.t -> Executable.t Deferred.t
