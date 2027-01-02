(** Owns the OpenXLA clients, device buffers and transfers for JIT execution. *)

open! Core
open! Fox_core

module Transfers : sig
  type t [@@deriving sexp_of]

  val create : ?measure_uploads:bool -> unit -> t
  val last_upload : t -> Time_ns.Span.t option
  val uploads : t -> int
  val downloads : t -> int
  val uploaded_elements : t -> int
  val downloaded_elements : t -> int
  val donations : t -> int
end

val device_put
  :  ?client:Openxla.Client.t
  -> ?device:int
  -> ?transfers:Transfers.t
  -> Value.t
  -> Value.t

val is_device : Value.t -> bool

(** Download into matching, exclusively accessible host storage. Keep the owner live and
    update its transfer counters only after a successful copy. *)
val blit_to_tensor : Value.t -> dst:Tensor.t -> unit

val check_placement : client:Openxla.Client.t -> device:int -> Value.t -> unit

(** True only when an upload proves [0 <= i < size] for every index. *)
val indices_in_bounds : Value.t -> size:int -> bool

(** Return the exact value to upload and its maximum if all indices are nonnegative. *)
val snapshot_indices : Value.t -> Value.t * int option

(** [with_buffer value ~f] lends a device buffer only for the synchronous call to [f]. The
    caller must retain it before scheduling work. Call [record_download] on the submitting
    thread once for a successful host copy. Returns [None] for host values. *)
val with_buffer
  :  Value.t
  -> f:(Openxla.Buffer.t @ local -> record_download:(unit -> unit) -> 'a) @ local once
  -> 'a option

(** Snapshot host storage and retain independent device handles for a background reader.
    Call [release] back on the submitting thread after the reader has finished, including
    on failure. *)
val snapshot : Value_tree.t -> tree:Value_tree.t * release:(unit -> unit)

val block_until_ready : Value.t -> unit
val release : Value.t -> unit

(** [donors] are parameter positions. If [check] is present, the last output holds the
    validity flags. It is read by the runtime and never returned to the caller. *)
val compile
  :  ?client:Openxla.Client.t
  -> ?dispatch:[ `Blocking | `Async ]
  -> out_shapes:Shape.t list
  -> check:Device_check.kind option
  -> donors:int list
  -> Openxla.Computation.t
  -> transfers:Transfers.t
  -> result:[ `Device | `Host ]
  -> Value.t list
  -> Value.t list
  -> Value.t list

(** One argument list per local device. All devices share one executable and donation
    layout. The validity flags, if present, cover every replica. *)
val compile_replicated
  :  client:Openxla.Client.t
  -> dispatch:[ `Blocking | `Async ]
  -> out_shapes:Shape.t list
  -> check:Device_check.kind option
  -> donors:int list
  -> Openxla.Computation.t
  -> transfers:Transfers.t
  -> result:[ `Device | `Host ]
  -> inputs:Value.t list iarray
  -> consts:Value.t list iarray
  -> Value.t list iarray
