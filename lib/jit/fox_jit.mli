(** OpenXLA execution on a shared CPU client by default. Use a compiled function, its
    device values and transfer counters from one domain at a time. *)

open! Core
open! Ox_kernel
open! Fox_core

module Transfers : sig
  (** Optional cumulative counters for calls sharing this tracker. Uploads and downloads
      count physical transfers, including scalar bounds checks and explicit host reads.
      Embedded literals do not count. Larger host captures count once per cached trace.
      Donations count output buffers for which PJRT actually consumed an input. *)
  type t [@@deriving sexp_of]

  (** [measure_uploads] waits for fresh input uploads before each execution. Use this only
      when profiling blocking calls. *)
  val create : ?measure_uploads:bool -> unit -> t

  (** Time spent preparing argument buffers and waiting for uploads on the last execution.
      [None] unless measurement is enabled. *)
  val last_upload : t -> Time_ns.Span.t option

  val uploads : t -> int
  val downloads : t -> int
  val uploaded_elements : t -> int
  val downloaded_elements : t -> int
  val donations : t -> int
end

module Upload : sig
  (** A single-use destination. No partially initialized device value is exposed. *)
  type t

  (** [reserve shape] allocates space for a future upload to the same local device as
      [device_put] (default 0). Reserve before dispatching independent work to give PJRT
      the opportunity to overlap the later transfer with that execution. This requires
      support for PJRT's asynchronous host transfers. It can increase peak device memory,
      and overlap is not guaranteed. *)
  val reserve
    :  ?client:Openxla.Client.t
    -> ?device:int
    -> ?transfers:Transfers.t
    -> Shape.t
    -> t

  val shape : t -> Shape.t

  (** Upload a matching host tensor once. This consumes the reservation even on error.
      Keep the source and all its aliases unchanged during the call. On return the
      destination is ready and the source can be reused immediately. The returned value
      supports the same operations and index checks as [device_put]. *)
  val put : t -> Tensor.t -> Value.t

  (** Release an unused destination immediately. This has no effect once [put] or another
      [cancel] has claimed the reservation. A dropped reservation retains its destination
      until collection. *)
  val cancel : t -> unit
end

(** Upload a tensor or acquire another owner on the same client and device. [device] is a
    zero-based index into the client's local devices and defaults to zero. Each owner can
    be released independently. Retaining a second owner prevents storage reuse.

    For host Int64 tensors up to 1 MiB, [device_put] scans a temporary snapshot and
    remembers the maximum if every index is nonnegative. The device value retains no host
    tensor. [jit] can then validate indices without downloading a scalar, including after
    slicing and reshaping. *)
val device_put
  :  ?client:Openxla.Client.t
  -> ?device:int
  -> ?transfers:Transfers.t
  -> Value.t
  -> Value.t

(** Copy a host tree once to each local device in client order. Each copy has independent
    ownership, suitable for donation to a [pmap] step. Pass the same initial parameters on
    every process. *)
val device_put_replicated
  :  (module Treeable.S with type t = 'a)
  -> client:Openxla.Client.t
  -> ?transfers:Transfers.t
  -> 'a
  -> 'a iarray

(** Build one host tree per local device, passing the global replica index to
    [make_shard]. Upload each tree to its device and return the copies in local device
    order. If construction or upload raises, release any copies already made. *)
val device_put_sharded
  :  (module Treeable.S with type t = 'a)
  -> client:Openxla.Client.t
  -> ?transfers:Transfers.t
  -> (replica:int -> 'a)
  -> 'a iarray

(** Tests storage location, including released or donated device values. *)
val is_device : Value.t -> bool

(** [blit_to_tensor value ~dst] waits for a device value and downloads it into writable
    host storage without consuming the device owner. Each successful call counts as one
    download. A host, released or donated source or a mismatch in dimensions or element
    type raises [Invalid_argument] before writing to [dst].

    Mutations are visible through aliases of [dst], including slices and host values made
    from it. Do not access that storage concurrently. After a device error the contents of
    [dst] are unspecified. *)
val blit_to_tensor : Value.t -> dst:Tensor.t -> unit

(** Wait for an upload or execution to finish without downloading the data. Host tensors
    are already ready. A released or donated device value raises [Invalid_argument]. *)
val block_until_ready : Value.t -> unit

(** Release a device owner immediately. Repeated calls and host values are harmless.
    Reading a released or donated value raises [Invalid_argument]. *)
val release : Value.t -> unit

(** [jit] traces [f] once per input tree structure, dimensions and element types. The
    trace snapshots each captured host tensor once. Fox embeds captures of at most 1024
    bytes as XLA constants and uploads larger captures to the device. Mutating the host
    tensor later has no effect on that trace. Each trace keeps its own device copy of
    larger host captures until the compiled function is collected. Call [device_put] first
    to share one copy across input shapes. Captured device values must remain live. Treat
    [f] as pure and pass changing values as inputs. With [~retrace:true], Fox runs [f] on
    each call and reuses compiled code for equivalent expressions.

    Index bounds are checked by default. Where the upload cannot establish a bound, [jit]
    checks the actual device indices and reads a single scalar. [~check_indices:false]
    skips index validation. Gather, scatter-add, [take_along_axis] and
    [scatter_add_along_axis] still clamp to the nearest endpoint of the indexed axis.
    Shape and type checks always run.

    By default, each scalar has its own buffer, so feeding a floating-point scalar result
    back as an input does not require a new executable. With [~pack_scalars:true], two or
    more host floating-point scalars of the same type can share one upload. Device scalars
    and donated values remain separate. Changing which scalars reside on the host can then
    trigger another compilation. Fox limits the number of packing layouts and can fall
    back to individual uploads.

    Donation choices and device index checks can select a different executable for the
    same trace. Device inputs and captured values must belong to the same client as the
    program.

    Results stay on the device by default on both CPU and CUDA. Unreachable buffers are
    automatically collected. Use [release] for immediate cleanup or [~result:`Host] for
    ordinary host tensors. Printing, reading tensor data and ordinary eager operations
    copy device data to the host on demand.

    The default [~dispatch:`Blocking] lets Fox collect unreachable buffers and retry a
    failed allocation once. Fox cannot retry execution after consuming donated inputs.
    [~dispatch:`Async] submits eligible device executions without waiting. Compilation,
    host results and runtime index validation remain synchronous. Pending results can be
    passed into another computation or released immediately. Use [block_until_ready] or a
    host read to observe any deferred execution error. Keep the number of outstanding
    steps bounded. Upload profiling waits on fresh input copies even with async dispatch.
    A deferred allocation failure is reported at the wait without retrying execution.

    [donate input] selects device leaves from the input by identity. Once execution starts
    all references to each selected value become invalid, even if execution or a
    device-side bounds check fails. Reuse of the underlying storage is optional. *)
val jit
  :  (module Treeable.S with type t = 'a)
  -> (module Treeable.S with type t = 'b)
  -> ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?pack_scalars:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Transfers.t
  -> f:('a -> 'b)
  -> unit
  -> ('a -> 'b) Staged.t

(** Trace [f] once for the shared input tree, shapes and types of all replicas. Supply one
    input per local device in device order. Each replica receives just its input and
    returns one output. Use [Value.Parallel] inside [f] to exchange information across the
    full group. All processes must stage and call the same program in the same order.

    Device inputs must already be on the corresponding device. Host inputs are uploaded as
    needed. Host captures are snapshotted once per typed trace. Pass device buffers as
    explicit inputs. Donation must select the same leaf positions everywhere. Preparation
    on every local device completes before any owner is consumed. Once submitted, a failed
    replicated execution is never retried.

    As with [jit], [~pack_scalars:true] lets two or more host floating-point scalars of
    the same type share an upload on each device. A position is eligible only if it is
    undonated and on the host for every local replica. All processes must use the same
    option and matching scalar placement on every call so that they compile the same
    parameter layout.

    Checked indexing reports an error on every process if any replica is out of bounds.
    With one process, if the bounds can be proven on all replicas from input snapshots or
    uploads, Fox caches an executable without that check. The fallback executable waits
    for a device check even in async mode. Multi-process calls keep the collective check
    for all runtime indices. *)
val pmap
  :  (module Treeable.S with type t = 'a)
  -> (module Treeable.S with type t = 'b)
  -> client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?pack_scalars:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Transfers.t
  -> f:('a -> 'b)
  -> unit
  -> ('a iarray -> 'b iarray) Staged.t

(** Single-input, single-output version of [jit]. *)
val jit'
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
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
  -> ?check_indices:bool
  -> Value.t Expr.t
  -> (Tensor.t list -> Tensor.t list -> Tensor.t Nonempty_list.t) Staged.t

val donation_aliases : 'a Expr.t -> Openxla.Computation.alias list

(** Trace both branches once per typed input tree, then run only the selected branch on
    the device. The predicate is a scalar Bool. Branches must return the same tree of
    shapes and types. Only the selected branch contributes index checks, including checks
    on captured indices. [~check_indices:false] skips validation and keeps index clamping.
    As with [jit], call the staged function outside a trace. The call always waits for the
    selected branch to finish. *)
val cond
  :  (module Treeable.S with type t = 'a)
  -> (module Treeable.S with type t = 'b)
  -> ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Transfers.t
  -> on_true:('a -> 'b)
  -> on_false:('a -> 'b)
  -> unit
  -> (predicate:Value.t -> 'a -> 'b) Staged.t

(** [scan state ~f ()] stages a loop over the leading axis of a tensor. Each iteration
    calls [f ~carry ~input] to produce the next [~carry] and one [~output] slice. The
    carry tree, shapes and types must be invariant. Returns the final [~carry] and stacked
    [~outputs]. The body is traced even for an empty leading axis. By default, a single
    scalar reports index errors from all executed iterations. Pass [~check_indices:false]
    to skip this check and keep index clamping. This standalone call always waits for the
    loop to finish. *)
val scan
  :  (module Treeable.S with type t = 'a)
  -> ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Transfers.t
  -> f:(carry:'a -> input:Value.t -> carry:'a * output:Value.t)
  -> unit
  -> (init:'a -> Value.t -> carry:'a * outputs:Value.t) Staged.t

module Private : sig
  (** Accept host values or a buffer belonging to this client and local device. This only
      checks placement, without retaining or reading a buffer. *)
  val check_placement : client:Openxla.Client.t -> device:int -> Value.t -> unit

  (** [Fox.scan] already has a dictionary for the pair of carry and input. *)
  val scan_pair
    :  (module Treeable.S with type t = 'a * Value.t)
    -> ?client:Openxla.Client.t
    -> ?print_hlo:bool
    -> ?check_indices:bool
    -> ?result:[ `Host | `Device ]
    -> ?transfers:Transfers.t
    -> f:(carry:'a -> input:Value.t -> carry:'a * output:Value.t)
    -> unit
    -> (init:'a -> Value.t -> carry:'a * outputs:Value.t) Staged.t
end

(** Run a fixed-length loop on all replicas. Supply one pair of initial carry and stacked
    inputs per local device. Every sequence has the same leading dimension. The step
    receives a single slice of each sequence. Its carry must retain its tree, shapes and
    types. The result pairs the final carry with all outputs stacked on the leading
    dimension. Both dictionaries must store the carry as [fst] and the remaining tree as
    [snd]. *)
val pmap_scan
  :  (module Treeable.S with type t = 'a * 'b)
  -> (module Treeable.S with type t = 'a * 'c)
  -> client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Transfers.t
  -> f:('a * 'b -> 'a * 'c)
  -> unit
  -> (('a * 'b) iarray -> ('a * 'c) iarray) Staged.t
