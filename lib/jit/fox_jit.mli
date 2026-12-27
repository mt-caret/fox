(** Blocking OpenXLA execution on a shared CPU client by default. Use a compiled function,
    its device values and transfer counters from one domain at a time. *)

open! Core
open! Ox_kernel
open! Fox_core

module Transfers : sig
  (** Optional cumulative counters for calls sharing this tracker. Uploads and downloads
      count tensors, including constants, scalar bounds checks and explicit host reads.
      Donations count output buffers for which PJRT actually consumed an input. *)
  type t [@@deriving sexp_of]

  val create : unit -> t
  val uploads : t -> int
  val downloads : t -> int
  val uploaded_elements : t -> int
  val downloaded_elements : t -> int
  val donations : t -> int
end

(** Upload a tensor or acquire another owner of a value on the same client. Each owner can
    be released independently. Retaining a second owner prevents storage reuse. *)
val device_put : ?client:Openxla.Client.t -> ?transfers:Transfers.t -> Value.t -> Value.t

(** Tests storage location, including released or donated device values. *)
val is_device : Value.t -> bool

(** Wait for an upload to finish without downloading the data. Host tensors are already
    ready. A released or donated device value raises [Invalid_argument]. *)
val block_until_ready : Value.t -> unit

(** Release a device owner immediately. Repeated calls and host values are harmless.
    Reading a released or donated value raises [Invalid_argument]. *)
val release : Value.t -> unit

(** [jit] traces [f] once per input tree structure, dimensions and element types. The
    trace snapshots captured host tensors on the device once. Mutating a captured host
    tensor later has no effect on that trace. Captured device values must remain live.
    Treat [f] as pure and pass changing values as inputs. With [~retrace:true], Fox runs
    [f] on each call and reuses compiled code for equivalent expressions.

    Donation choices and device index checks can select a different executable for the
    same trace. Both host and device inputs are accepted. Device inputs and captured
    values must belong to the same client as the program.

    Results stay on the device by default on both CPU and CUDA. Unreachable buffers are
    automatically collected. Use [release] for immediate cleanup or [~result:`Host] for
    ordinary host tensors. Printing, reading tensor data and ordinary eager operations
    copy device data to the host on demand.

    [donate input] selects device leaves from the input by identity. Once execution starts
    all references to each selected value become invalid, even if execution or a
    device-side bounds check fails. Reuse of the underlying storage is optional. *)
val jit
  :  (module Treeable.S with type t = 'a)
  -> (module Treeable.S with type t = 'b)
  -> ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Transfers.t
  -> f:('a -> 'b)
  -> unit
  -> ('a -> 'b) Staged.t

(** Single-input, single-output version of [jit]. *)
val jit'
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?result:[ `Host | `Device ]
  -> ?donate:(Value.t -> Value.t list)
  -> ?transfers:Transfers.t
  -> f:(Value.t -> Value.t)
  -> unit
  -> (Value.t -> Value.t) Staged.t

(** Compile a traced expression for host inputs and results. The arguments are the tensors
    for the parameters followed by a separate list of hoisted constants. *)
val xla_callable
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> Value.t Expr.t
  -> (Tensor.t list -> Tensor.t list -> Tensor.t Nonempty_list.t) Staged.t

val donation_aliases : 'a Expr.t -> Openxla.Computation.alias list

module For_testing : sig
  val compile_unchecked
    :  ?client:Openxla.Client.t
    -> Value.t Expr.t
    -> Tensor.t list
    -> Tensor.t list
    -> Tensor.t iarray
end

(** Trace both branches once per typed input tree, then run only the selected branch on
    the device. The predicate is a scalar Bool. Branches must return the same tree of
    shapes and types. Index errors in an inactive branch are ignored. As with [jit], call
    the staged function outside a trace. *)
val cond
  :  (module Treeable.S with type t = 'a)
  -> (module Treeable.S with type t = 'b)
  -> ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Transfers.t
  -> on_true:('a -> 'b)
  -> on_false:('a -> 'b)
  -> unit
  -> (predicate:Value.t -> 'a -> 'b) Staged.t

(** [scan state ~f ()] stages a loop over the leading axis of a tensor. Each iteration
    takes the current carry and one slice, returning a new carry and one output. The carry
    tree, shapes and types must be invariant. Returns the final carry and stacked outputs.
    The body is traced even for an empty leading axis. This is a standalone compiled loop. *)
val scan
  :  (module Treeable.S with type t = 'a)
  -> ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Transfers.t
  -> f:('a -> Value.t -> 'a * Value.t)
  -> unit
  -> (init:'a -> Value.t -> 'a * Value.t) Staged.t
