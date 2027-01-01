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

val element_type : Type.Packed.t -> Openxla.Element_type.t

module Upload : sig
  type t

  val reserve
    :  ?client:Openxla.Client.t
    -> ?device:int
    -> ?transfers:Transfers.t
    -> Shape.t
    -> t

  val shape : t -> Shape.t
  val put : t -> Tensor.t -> Value.t
  val cancel : t -> unit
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

val block_until_ready : Value.t -> unit
val release : Value.t -> unit

(** [donors] are parameter positions. If [checked], the last output is the bounds
    predicate. It is read by the runtime and never returned to the caller. *)
val compile
  :  ?client:Openxla.Client.t
  -> ?dispatch:[ `Blocking | `Async ]
  -> out_shapes:Shape.t list
  -> checked:bool
  -> donors:int list
  -> Openxla.Computation.t
  -> transfers:Transfers.t
  -> result:[ `Device | `Host ]
  -> Value.t list
  -> Value.t list
  -> Value.t list

(** One argument list per local device. All devices share one executable and donation
    layout. The bounds predicate, if present, is global. *)
val compile_replicated
  :  client:Openxla.Client.t
  -> dispatch:[ `Blocking | `Async ]
  -> out_shapes:Shape.t list
  -> checked:bool
  -> donors:int list
  -> Openxla.Computation.t
  -> transfers:Transfers.t
  -> result:[ `Device | `Host ]
  -> inputs:Value.t list iarray
  -> consts:Value.t list iarray
  -> Value.t list iarray
