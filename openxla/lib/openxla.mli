(** Build and execute OpenXLA computations on CPU devices or NVIDIA GPUs.

    Host arrays use C layout and static shapes of rank at most 16. Operations retain their
    builder, and buffers and executables retain their client. Builders must not be used
    concurrently.

    Use [Buffer.with_scope] or [Buffer.release] for deterministic buffer cleanup.
    Unreleased handles have GC finalizers as a fallback. The GC accounts for a buffer's
    logical byte size once across retained handles. Successful donation transfers that
    accounting to the result.

    Compilation, transfers and execution release the OCaml runtime lock. Execution waits
    for completion by default. Asynchronous dispatch and input donation are opt-in. *)

open! Base
open! Ox_kernel

(** An error reported by the native backend or its loader. Invalid OCaml arguments may
    also raise [Invalid_argument]. A native graph-construction error may leave the builder
    in an error state; discard that builder. *)
exception Error of string

module Backend : sig
  (** Select a native [libopenxla.so] before the first native operation. Normally it is
      located automatically, or via [OPENXLA_LIBRARY]. The loaded backend remains resident
      until process exit. *)
  val load : string -> unit
end

module Element_type : sig
  type t =
    | F32
    | F64
    | S32
    | S64
    | Pred
    | S8
    | U8
    | S16
    | U16
    | F16
    | BF16
  [@@deriving equal]

  (** [Bigarray.char] represents [Pred] with bytes 0 and 1. Signed and unsigned 8- and
      16-bit kinds map to their corresponding integers. [Bigarray.float16] represents
      [F16]. Use the explicit bit-pattern functions for [BF16]. Raises [Invalid_argument]
      for unsupported Bigarray kinds. *)
  val of_kind : ('a, 'b) Bigarray.kind -> t

  val to_string : t -> string
end

module Shape : sig @@ portable
  type t : value mod contended portable

  (** Copies the dimensions. *)
  val create : Element_type.t -> int array -> t

  (** Retains the immutable dimensions without copying. *)
  val create_iarray : Element_type.t -> int iarray -> t

  val element_type : t -> Element_type.t [@@zero_alloc]

  (** Returns a copy. Scalars have dimensions [[||]]. *)
  val dims : t -> int array

  (** Returns the immutable dimensions without copying. *)
  val dims_iarray : t -> int iarray
  [@@zero_alloc]

  (** [dim shape i] returns the size of axis [i] (zero-based). Raises [Invalid_argument]
      if [i] is outside the shape. *)
  val dim : t -> int -> int
  [@@zero_alloc]

  val rank : t -> int [@@zero_alloc]
  val num_elements : t -> int [@@zero_alloc]
  val to_string : t -> string
end

module Client : sig @@ portable
  type t : value mod contended portable

  val cpu : unit -> t

  (** Open [count] virtual CPU devices for local replicated execution. *)
  val cpus : count:int -> t

  (** Open a single CUDA device (default ordinal 0, after CUDA_VISIBLE_DEVICES). The PJRT
      plugin path defaults to [OPENXLA_GPU_PLUGIN], then [pjrt_c_api_gpu_plugin.so]
      alongside [libopenxla.so]. Only one CUDA plugin can be loaded per process. Failure
      raises [Error]. The allocator defaults to growing on demand with a memory fraction
      of 0.75. Supply a fraction greater than 0 and at most 1. *)
  val gpu
    :  ?plugin:string
    -> ?device:int
    -> ?memory_fraction:float
    -> ?preallocate:bool
    -> unit
    -> t

  (** Open a client backed by an external PJRT C API plugin (such as Apple Metal plugins
      [jax-graft] / [metal-pjrt-core] with [~name:"mtl"] or [jax-mps] with [~name:"mps"]).
      Computations are lowered from HLO to StableHLO MLIR before compilation. *)
  val plugin : name:string -> path:string -> unit -> t

  (** Open a Metal PJRT client on Apple Silicon. The plugin path defaults to
      [OPENXLA_METAL_PLUGIN]. When [name] is omitted, it is inferred as ["mps"] if the
      plugin filename contains ["mps"] and ["mtl"] otherwise. *)
  val metal : ?plugin:string -> ?name:string -> unit -> t

  (** Open CUDA devices in strictly increasing ordinal order after CUDA_VISIBLE_DEVICES.
      Buffers use the zero-based position in [devices], so [: 1; 3 :] maps local indices 0
      and 1 to CUDA ordinals 1 and 3. Other options are as for [gpu]. *)
  val gpus
    :  ?plugin:string
    -> ?memory_fraction:float
    -> ?preallocate:bool
    -> devices:int iarray @ local
    -> unit
    -> t

  (** Connect [num_processes] CUDA workers, each with the same number of local
      [devices] as for [gpus]. Process zero hosts XLA's coordinator at
      [coordinator_address], for example ["127.0.0.1:12345"]. The connection is
      unauthenticated and unencrypted. Use only on a trusted network.

      Each worker supplies a distinct [process_id] in [[0, num_processes)].
      Replica order is process order, then local device order. All workers must
      run the same collective operations in the same order and call [shutdown]
      before exiting. [timeout_seconds] defaults to 120 for registration,
      heartbeats and shutdown. PJRT and CUDA operations have their own deadlines. *)
  val distributed_gpus
    :  ?plugin:string
    -> ?memory_fraction:float
    -> ?preallocate:bool
    -> ?timeout_seconds:int
    -> devices:int iarray @ local
    -> coordinator_address:string
    -> process_id:int
    -> num_processes:int
    -> unit
    -> t

  (** As [distributed_gpus], reading [OPENXLA_COORDINATOR_ADDRESS], [OPENXLA_PROCESS_ID]
      and [OPENXLA_NUM_PROCESSES] from the environment.
      [openxla-run --devices 0,1,2,3 --devices-per-process 2 -- program] runs two workers.
      It sets [CUDA_VISIBLE_DEVICES] and [OPENXLA_LOCAL_DEVICE_COUNT] for each worker.
      Omit [devices] to use all assigned GPUs. An explicit selection must list the whole
      group in local order starting at zero, here [[: 0; 1 :]] on both workers. With a
      custom launcher that omits the count, [devices] defaults to device zero. *)
  val distributed_gpus_from_env
    :  ?plugin:string
    -> ?memory_fraction:float
    -> ?preallocate:bool
    -> ?timeout_seconds:int
    -> ?devices:int iarray @ local
    -> unit
    -> t

  (** Wait for submitted work and the other processes, then stop the distributed runtime.
      Further uploads, compilations and executions raise [Error]. Repeated calls and calls
      on local clients have no effect. *)
  val shutdown : t -> unit

  val platform_name : t -> string

  (** Device kind of the first local device. *)
  val device_kind : t -> string

  module Cuda_capability : sig
    type t =
      { major : int
      ; minor : int
      }
    [@@deriving sexp_of]
  end

  (** The CUDA compute capability reported by PJRT, or [None] on other platforms, when
      unavailable, or when devices across the client disagree. *)
  val cuda_capability : t -> Cuda_capability.t option

  (** Number of addressable devices in this process. *)
  val local_device_count : t -> int

  (** Total number of devices across processes. *)
  val device_count : t -> int

  (** This process's zero-based rank, or zero for a local client. *)
  val process_index : t -> int

  (** Allocator bytes currently in use on the first local device if the backend reports
      them. This includes allocations outside the bindings and excludes idle pool space. A
      completed transfer can still have an allocator cleanup callback in flight. *)
  val bytes_in_use : t -> int64 option
end

module Buffer : sig @@ portable
  type t : value mod contended portable

  (** Copy host data to local device [device] (default 0). The host array can be mutated
      after this call returns. *)
  val of_bigarray
    :  ?device:int
    -> Client.t
    -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local
    -> t @ unique

  (** Returns a fresh C-layout array. The kind must match the buffer's type. *)
  val to_bigarray
    :  t @ local
    -> kind:('a, 'b) Bigarray.kind
    -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t

  (** Copy into an existing C-layout array. This waits for the producer and validates the
      destination dimensions and kind before copying. Do not access [dst] or its aliases
      concurrently with a transfer. After a device error the destination contents are
      unspecified. *)
  val blit_to_bigarray
    :  t @ local
    -> dst:('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local
    -> unit

  val of_bf16_bits
    :  ?device:int
    -> Client.t
    -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t @ local
    -> t @ unique

  (** Copy raw bfloat16 bit patterns without a numeric conversion. *)
  val to_bf16_bits
    :  t @ local
    -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t

  (** As [blit_to_bigarray], copying raw BF16 bits to unsigned 16-bit storage. *)
  val blit_to_bf16_bits
    :  t @ local
    -> dst:(int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t
       @ local
    -> unit

  (** Zero-based local device index. *)
  val device : t @ local -> int

  val shape : t @ local -> Shape.t

  (** Wait for pending work, including asynchronous uploads, without copying data back to
      the host. Reports execution failures from this buffer's producer and its inputs. The
      runtime lock is released while waiting. *)
  val await_ready : t @ local -> unit

  (** Acquire an independent owner of the same device buffer without copying tensor data.
      Use this to keep a result beyond the end of a scope. *)
  val retain : t @ local -> t @ unique

  (** Consume this handle. Use [shape (borrow_ b)] and similar temporary borrows before
      [release b]. OxCaml rejects later uses of [b]. Retained handles and active native
      operations keep the storage alive. *)
  val release : t @ local unique -> unit

  (** Transfer ownership to [with_release b f]. It lends the buffer to [f] and releases it
      when [f] returns or raises. *)
  val with_release : t @ local unique -> (t @ local -> 'a) @ local once -> 'a

  (** Snapshot of live owners, including temporary native borrows. For diagnostics only. *)
  val reference_count : t @ local -> int

  (** The input index consumed by PJRT for this aliased output, if any. Donation permits
      reuse but does not guarantee the same device address. *)
  val donated_parameter : t @ local -> int option

  type scope

  (** Release all handles registered with this scope on return or exception. Only the
      [_in] functions register handles. Scopes can be nested. The callback cannot return a
      borrowed handle directly. *)
  val with_scope : (scope @ local -> 'a) @ local once -> 'a

  (** As [with_scope], preserving ownership of a unique result. Use this with [retain] to
      return a buffer that can be released explicitly. *)
  val with_scope_unique : (scope @ local -> 'a @ unique) @ local once -> 'a @ unique

  val of_bigarray_in
    :  ?device:int
    -> scope @ local
    -> Client.t
    -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local
    -> t @ local

  val of_bf16_bits_in
    :  ?device:int
    -> scope @ local
    -> Client.t
    -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t @ local
    -> t @ local

  (** Retain an independent owner until the given scope ends. *)
  val retain_in : scope @ local -> t @ local -> t @ local
end

(** An ordered partition of the global replica IDs. Member order determines slice order in
    every collective, independently of the order of local devices. *)
module Replica_groups : sig @@ portable
  type t : value mod contended portable

  (** Each ID from zero through [replicas - 1] must occur exactly once. At least one
      nonempty group is required, and all groups must have the same size. *)
  val create : int iarray iarray -> t

  val members : t -> int iarray iarray
  val group_size : t -> int
  val replicas : t -> int

  (** The zero-based position of a global replica in its own group. *)
  val rank : t -> replica:int -> int
end

module Builder : sig
  type t

  val create : string -> t
end

module Op : sig
  type t

  (** Parameter indices must be contiguous starting at zero. *)
  val parameter : Builder.t -> index:int -> ?name:string -> Shape.t -> t

  (** Copies the array into the computation. *)
  val constant : Builder.t -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local -> t

  val constant_bf16_bits
    :  Builder.t
    -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t @ local
    -> t

  (** Numeric constants take unboxed Ox values, e.g. [scalar_f32 builder #1.25s]. Native
      code passes the number directly to C. Constructing the operation still allocates its
      handle. *)
  val scalar_f32 : Builder.t -> f32 -> t

  val scalar_f64 : Builder.t -> f64 -> t
  val scalar_s32 : Builder.t -> i32 -> t
  val scalar_s64 : Builder.t -> i64 -> t
  val scalar_pred : Builder.t -> bool -> t
  val shape : t @ local -> Shape.t

  (** Fused causal self-attention on the matching CUDA plugin. A single BF16 or F16
      argument of shape [[batch; time; 3; heads; depth]] packs the queries, keys and
      values along the third axis, in that order. The result has shape
      [[batch; time; heads; depth]]. cuDNN uses scale [1 / sqrt depth] and Float32
      accumulation. Each dimension must be positive and [depth] a multiple of eight.
      Hardware and cuDNN can rule out additional shapes at compile time. *)
  module Cudnn_attention : sig
    type op = t
    type dropout = rate:float * seed:op
    type t

    (** [window] counts visible keys including the query's own position. With [window:w],
        query [i] sees keys from [max 0 (i - w + 1)] through [i]. The window must be
        positive. Omitting it or specifying at least the sequence length gives full causal
        attention. Combining a restricted window with dropout requires cuDNN 9.10.2 or
        later.

        A dropout rate strictly between zero and one masks attention probabilities before
        multiplication by the values. A scalar S64 [seed] supplies a new cuDNN random
        stream. Reusing the seed reproduces the mask within the same executable. Dropout
        requires the matching CUDA plugin. The cuDNN engine controls the probability
        resolution and can share mask decisions across query rows. For example, a rate of
        [0.2] gave about [51. /. 256.] on a B300 with cuDNN 9.29. *)
    val forward : ?window:int -> ?dropout:dropout -> op -> t

    val output : t -> op

    (** Differentiate the forward call, reusing its window, softmax statistics and dropout
        seed. The cotangent must match the output. The result is the packed gradient with
        the same shape and type as the argument to [forward]. cuDNN requires at least two
        time steps for the backward pass, with or without dropout. On SM10 GPUs,
        deterministic backward requires cuDNN 9.18 or later and disallows dropout. *)
    val backward : t -> cotangent:op -> op

    (** Runtime document boundaries for causal attention. *)
    module Segments : sig
      type t

      (** [create ~slots_per_row starts] accepts a Pred matrix of shape [[batch; time]].
          The first token of every row starts a document even when its bit is clear. Each
          other true bit starts a new document. [slots_per_row] must be between two and
          [time] inclusive. The capacity [batch * slots_per_row] is shared across rows. No
          token is padding. *)
      val create : slots_per_row:int -> op -> t

      (** Scalar Pred. Check this flag before consuming the result. If capacity is
          exceeded, the forward result and all three gradients are zero. The metadata
          retains every row start and the earliest remaining starts that fit. *)
      val overflow : t -> op

      (** S32 vector of [capacity] lengths, with zeros for unused slots. *)
      val lengths : t -> op

      (** S32 vector of [capacity + 1] token offsets in row-major order. Includes the
          final exclusive end, repeated for unused slots. *)
      val offsets : t -> op
    end

    (** Causal attention with separate query, key and value tensors. No dropout. Inputs
        have shape [batch, time, heads, depth] and the same BF16 or F16 type. The depth
        must be a multiple of eight up to 128. Query heads form equal consecutive groups
        sharing one key and value head. This includes ordinary multi-head attention and a
        single key/value head. *)
    module Separate : sig
      type t

      (** The positive [window] includes the current position. With [segments], each
          document attends only within its own boundaries, even with a larger window. All
          element offsets into each projection must fit in S32. Check [Segments.overflow]
          at runtime. *)
      val forward
        :  ?segments:Segments.t
        -> ?window:int
        -> query:op
        -> key:op
        -> value:op
        -> unit
        -> t

      (** The result has the shape of the query. *)
      val output : t -> op

      (** Return one gradient per input. Each key and value head receives the sum of
          contributions from its query group. Requires at least two time steps. The pinned
          cuDNN frontend rejects deterministic backward with [segments] on SM8x and SM12x
          GPUs. Use unfused attention there if determinism is required. *)
      val backward : t -> cotangent:op -> query:op * key:op * value:op
    end
  end

  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t
  val min : t -> t -> t
  val max : t -> t -> t

  (** Elementwise arithmetic accepts equal shapes or a scalar operand. *)
  val pow : t -> t -> t

  (** XLA Dot for vectors and matrices. The optional [precision] applies to both operands.
      [`Default] lets XLA choose the precision, which may include TF32 on NVIDIA GPUs.
      [`High] and [`Highest] request increasing precision. This setting leaves the operand
      and result types unchanged. *)
  val dot : ?precision:[ `Default | `High | `Highest ] -> t -> t -> t

  (** Multiply the last two dimensions as matrices. Leading batch dimensions align from
      the right and must match or have size one. A vector acts as a row on the left or a
      column on the right, with that extra dimension removed from the result. Two vectors
      give a scalar. [precision] is as in [dot]. *)
  val matmul : ?precision:[ `Default | `High | `Highest ] -> t -> t -> t

  (** Same shapes as [matmul], with two [BF16] operands and an [F32] result. XLA receives
      the output type on the dot operation before rounding. [precision] is as in [dot]. *)
  val matmul_f32 : ?precision:[ `Default | `High | `Highest ] -> t -> t -> t

  (** Experimental products over contiguous runs of matrix rows. Each dimension must fit a
      positive signed 32-bit integer. Matrices are F32 or BF16 and use XLA's default dot
      precision. Requires CUDA compute capability 8.0 or later. Computations containing
      these operations enable XLA's experimental Triton ragged-dot fallback for products
      unsupported by cuDNN. *)
  module Ragged_dot : sig
    type op = t
    type t

    (** [of_ids builder ~groups ids] counts each ID in the nonempty S64 vector [ids] after
        clamping to [0 .. groups - 1]. The counts partition the rows of every matrix into
        contiguous runs in ascending group order. The first run has as many rows as there
        are zeros in [ids], the next as many as there are ones, and so on. Groups may be
        empty. No matrix rows are reordered. *)
    val of_ids : Builder.t -> groups:int -> op -> t

    (** Multiply each run of [lhs : rows × inputs] by its own matrix from
        [rhs : groups × inputs × outputs]. The result has shape [rows × outputs]. *)
    val matmul : t -> lhs:op -> rhs:op -> op

    (** Like [matmul] with each matrix in [rhs] transposed. This maps an output cotangent
        of shape [rows × outputs] back to [rows × inputs]. *)
    val matmul_transposed : t -> lhs:op -> rhs:op -> op

    (** For each group, contract corresponding runs of [lhs : rows × inputs] and
        [rhs : rows × outputs] along their row dimension. The result has shape
        [groups × inputs × outputs] and contains zeros for empty groups. *)
    val outer_sum : t -> lhs:op -> rhs:op -> op
  end

  (** Round an F32 array to the nearest finite E2M1 value and return it as F32. Finite
      inputs saturate at +/-6. Ties round to even. *)
  val round_f4e2m1fn : t -> t

  (** Like [round_f4e2m1fn], using E4M3 block scales with range +/-448. *)
  val round_f8e4m3fn : t -> t

  (** Round F32 through E5M2, saturating at +/-57344. Ties round to even. Return F32. *)
  val round_f8e5m2 : t -> t

  (** Decode each byte of a U8 array as an E4M3FN bit pattern, returning an F32 array of
      the same shape. Bytes [0x7f] and [0xff] represent NaNs. This can consume the output
      of a kernel that stores FP8 values without a host conversion. *)
  val decode_f8e4m3fn : t -> t

  (** CUDA block-scaled matrix product. For [lhs] of shape [m,k] and [rhs] of shape [n,k],
      the result has shape [m,n]. Each input row has one scale per 16 consecutive values.
      All arguments and the result use F32. The inputs round to E2M1, the block scales to
      E4M3, and the scalar [scale] multiplies the whole product. Dimensions must be
      positive and [k] divisible by 32. XLA selects a cuDNN kernel on supported Blackwell
      devices. *)
  val nvfp4_dot : lhs:t -> rhs:t -> lhs_scales:t -> rhs_scales:t -> scale:t -> t

  (** Like [nvfp4_dot] with two E2M1 codes per U8 input byte. The low nibble encodes the
      even column, and the high nibble encodes the next column. For [k] divisible by 32,
      the input shapes are [m,k/2] and [n,k/2]. The F32 block scales still have shapes
      [m,k/16] and [n,k/16]. *)
  val packed_nvfp4_dot : lhs:t -> rhs:t -> lhs_scales:t -> rhs_scales:t -> scale:t -> t

  val eq : t -> t -> t
  val ne : t -> t -> t
  val lt : t -> t -> t
  val le : t -> t -> t
  val gt : t -> t -> t

  (** Elementwise comparisons return [Pred] arrays. *)
  val ge : t -> t -> t

  val bit_and : t -> t -> t
  val bit_or : t -> t -> t
  val bit_xor : t -> t -> t

  (** Logical operations on predicates and bitwise operations on integers. *)
  val bit_not : t -> t

  (** Choose between equally shaped values with a predicate mask of the same shape or a
      scalar predicate. *)
  val select : mask:t -> on_true:t -> on_false:t -> t

  val neg : t -> t
  val exp : t -> t
  val log : t -> t
  val tanh : t -> t
  val sqrt : t -> t
  val abs : t -> t
  val sin : t -> t
  val cos : t -> t
  val expm1 : t -> t
  val log1p : t -> t
  val rsqrt : t -> t
  val erf : t -> t
  val sigmoid : t -> t
  val zeros_like : t -> t
  val ones_like : t -> t

  (** Identity in the graph. Prevents XLA from optimizing across this operation. *)
  val optimization_barrier : t -> t

  (** Put all operands behind a single optimization barrier. Each result depends on every
      operand and retains its own shape and element type. All operands must belong to the
      same builder. Empty input returns an empty array. *)
  val optimization_barrier_many : t iarray @ local -> t iarray

  (** A pair of zero-based input and output indices. [Computation.alias] uses the same
      type. *)
  type alias =
    { parameter : int
    ; output : int
    }

  (** [unsafe_triton_call ~name ~ir ... operands] stages a pure CUDA kernel compiled by
      XLA from Triton IR. No Python or Triton installation is needed at runtime. [ir] must
      define the public [tt.func] named [name]. It receives one pointer per operand
      followed by one per result in the given order. All tensors are dense and row-major.
      At least one input and one output are required.

      Each [aliases] entry requires the indicated input and result to share storage during
      the call. Each index may appear once, and paired shapes and element types must
      match. XLA may copy a live input before the call. Donating an input to the whole
      computation requires separate permission at execution time. Aliases default to the
      empty array.

      Use only trusted source. The caller must ensure that pointer types, dimensions and
      grid agree, that every output is fully initialized, and that the kernel writes only
      through result pointers and stays within bounds. When using aliases, finish reading
      each input element before any thread overwrites it, including through repeated
      operands. Different thread blocks cannot synchronize through a block barrier. A
      mistake can corrupt device memory. TTIR and this experimental custom call depend on
      the pinned XLA revision. *)
  val unsafe_triton_call
    :  ?aliases:alias iarray @ local
    -> name:string
    -> ir:string
    -> grid:(x:int * y:int * z:int)
    -> num_warps:int
    -> num_stages:int
    -> results:Shape.t iarray
    -> t iarray @ local
    -> t iarray

  (** Select a static half-open interval on each axis, taking every [stride]th element
      starting at [start]. Each axis requires [0 <= start <= limit <= size] and a positive
      stride (default one). *)
  val slice : ?strides:int array -> t -> starts:int array -> limits:int array -> t

  (** Return the operand with a rectangular region replaced by [update]. Both have the
      same rank and element type. [starts] contains one scalar per dimension, all of the
      same signed integer type. XLA clamps each start so the entire update fits. *)
  val dynamic_update_slice : t -> update:t -> starts:t iarray @ local -> t

  (** Global zero-based replica index as an [S64] scalar. *)
  val replica_id : Builder.t -> t

  (** Position of this replica within its group, as an [S64] scalar. For example, in
      [[: [: 2; 0 :]; [: 3; 1 :] :]] replica zero has rank one. *)
  val replica_rank : Builder.t -> groups:Replica_groups.t -> t

  (** Sum a numeric operand elementwise within each group. All collectives default to a
      single group in global replica order. Replicas must execute collectives in the same
      order, including in branches and loops. *)
  val all_reduce_sum : ?groups:Replica_groups.t -> t -> t

  (** Concatenate operands along [axis] in group order. [replicas] is the global count,
      even when [groups] is supplied. Negative axes count from the end. *)
  val all_gather : ?groups:Replica_groups.t -> t -> axis:int -> replicas:int -> t

  (** Sum numeric operands within each group, split the sum into equal slices along [axis]
      and give rank [i] slice [i]. The axis length must be divisible by the group size.
      This is the transpose of [all_gather] for the same groups and axis. *)
  val reduce_scatter_sum : ?groups:Replica_groups.t -> t -> axis:int -> replicas:int -> t

  (** Split the operand along [split_axis] into one equal-sized block per group member.
      Each rank [i] receives block [i] from every member and concatenates the blocks along
      [concat_axis] in group order. The axes may coincide. Negative axes count from the
      end. [replicas] is the global count. Swapping the axes in the same groups gives both
      the inverse and the transpose. *)
  val all_to_all
    :  ?groups:Replica_groups.t
    -> t
    -> split_axis:int
    -> concat_axis:int
    -> replicas:int
    -> t

  (** [targets] has one entry per rank in a group. In every group, rank [i] sends to
      [targets.:(i)] when present. A replica with no incoming value receives zeros. Each
      destination may occur at most once. For example, [[: Some 1; Some 0 :]] exchanges
      the operands in each pair. *)
  val collective_permute
    :  ?groups:Replica_groups.t
    -> t
    -> targets:int option iarray @ local
    -> t

  (** Fill a numeric array with the zero-based coordinate along [axis], converted to the
      element type of the shape. Negative axes count from the end. *)
  val iota : Builder.t -> axis:int -> Shape.t -> t

  (** Stable sorting permutation of a numeric array along [axis]. Returns [S64] indices
      with the same dimensions as the operand. Negative axes count from the end. NaNs come
      last in ascending order and first in descending order. Signed zeros compare equal,
      as do all NaNs. *)
  val argsort : t -> axis:int -> descending:bool -> t

  (** Gather slices in the order given by an [S32] or [S64] vector. Its length replaces
      the selected dimension. Negative axes count from the end. XLA clamps out-of-range
      indices to the nearest valid index. Selecting from an empty axis requires an empty
      index vector. *)
  val index_select : t -> axis:int -> indices:t -> t

  (** Add slices of [updates] to a numeric input along [axis]. The shape and element type
      of [updates] must match [index_select] with the same [S32] or [S64] vector. Repeated
      indices accumulate in unspecified order. XLA drops out-of-range updates. Negative
      axes count from the end. *)
  val index_add : t -> axis:int -> indices:t -> updates:t -> t

  (** Join one or more tensors along [axis]. Element types and all other dimensions must
      match. Negative axes count from the end. *)
  val concatenate : t array -> axis:int -> t

  (** As [concatenate], borrowing the immutable operand array for this call. *)
  val concatenate_iarray : t iarray @ local -> axis:int -> t

  val reshape : t -> int array -> t

  (** The array is a permutation of input axes. *)
  val transpose : t -> int array -> t

  (** [axes.(i)] maps input axis [i] into the output dimensions. *)
  val broadcast_in_dim : t -> dims:int array -> axes:int array -> t

  (** {2 Reductions}

      Axes must be distinct. Negative axes count from the end. An empty list of axes
      leaves the input unchanged. Reduced dimensions are removed unless [keep_dims] is
      true, in which case their size is one. All reductions preserve the input element
      type. *)

  val reduce_sum : ?keep_dims:bool -> t -> axes:int array -> t
  val reduce_prod : ?keep_dims:bool -> t -> axes:int array -> t
  val reduce_min : ?keep_dims:bool -> t -> axes:int array -> t

  (** Numeric inputs only. On an empty dimension, sum returns zero, product returns one,
      min returns the type's upper bound and max its lower bound. *)
  val reduce_max : ?keep_dims:bool -> t -> axes:int array -> t

  val reduce_all : ?keep_dims:bool -> t -> axes:int array -> t

  (** Predicate inputs only. On an empty dimension, [reduce_all] returns true and
      [reduce_any] returns false. *)
  val reduce_any : ?keep_dims:bool -> t -> axes:int array -> t

  (** Floating-point mean. Accumulates [F16] and [BF16] in [F32]. The mean of an empty
      dimension is NaN. *)
  val reduce_mean : ?keep_dims:bool -> t -> axes:int array -> t

  val softmax : ?axis:int -> t -> t

  (** Normalize floating-point inputs along [axis] (default [-1]) after subtracting the
      maximum. Computations on [F16] and [BF16] use [F32] internally. [log_softmax]
      computes log probabilities directly. *)
  val log_softmax : ?axis:int -> t -> t

  (** Convert each element to the given type. Converting to a narrower floating-point type
      and back preserves the intermediate rounding. *)
  val convert : t -> Element_type.t -> t

  (** Reinterpret each element as a value of the same bit width, preserving its bits. *)
  val bitcast : t -> Element_type.t -> t

  (** {2 Immutable dimensions and axes}

      These operations accept immutable arrays, including stack-allocated arguments. Their
      semantics match the corresponding array operations. No reference to the supplied
      dimensions or axes is retained. *)

  val slice_iarray
    :  ?strides:int iarray @ local
    -> t
    -> starts:int iarray @ local
    -> limits:int iarray @ local
    -> t

  val reshape_iarray : t -> int iarray @ local -> t
  val transpose_iarray : t -> int iarray @ local -> t

  val broadcast_in_dim_iarray
    :  t
    -> dims:int iarray @ local
    -> axes:int iarray @ local
    -> t

  val reduce_sum_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_prod_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_min_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_max_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_all_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_any_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_mean_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
end

module Computation : sig @@ portable
  type t : value mod contended portable

  (** A possible input/output alias. Indices start at zero. Each index can appear once,
      and paired arrays must have identical types and dimensions. [build] has one output
      at index zero. *)
  type alias = Op.alias =
    { parameter : int
    ; output : int
    }

  val build : ?aliases:alias list -> Op.t -> t

  (** Builds a computation with one or more array outputs. All roots must share a builder.
      A successful build consumes that builder. The resulting computation can be compiled
      again. Aliases default to the empty list and require separate permission at
      execution time. *)
  val tuple : ?aliases:alias list -> Op.t array -> t

  (** As [tuple], borrowing the immutable roots and aliases for this call. Both arrays may
      be stack allocated. *)
  val tuple_iarray : ?aliases:alias iarray @ local -> Op.t iarray @ local -> t

  (** Repeat [body] while [condition] holds. Both computations take the state arrays as
      separate parameters in order. Build [condition] with [build] and a scalar predicate,
      and [body] with [tuple] matching the nonempty [init] exactly. Nested computations
      cannot have donation aliases. *)
  val while_loop : init:Op.t iarray @ local -> condition:t -> body:t -> Op.t iarray

  (** Choose one computation using a scalar predicate. Both branches must return matching
      tuples without donation aliases. Each receives its own operand list as separate
      parameters, which may be empty. *)
  val conditional
    :  predicate:Op.t
    -> on_true:t * Op.t iarray @ local
    -> on_false:t * Op.t iarray @ local
    -> Op.t iarray

  (** Unoptimized HLO for inspecting the computation before compilation. *)
  val to_hlo_text : t -> string
end

module Executable : sig @@ portable
  type t : value mod contended portable

  (** Compile for the first local device. *)
  val compile : Client.t -> Computation.t -> t

  (** Compile one replica per device. All replicas run the same computation with their own
      parameters and share the same input/output alias specification. *)
  val compile_replicated : Client.t -> Computation.t -> t

  (** One row per local device, in local device order. Each argument must already be on
      that device. The inner rows follow the parameter and output orders of [run]. *)
  val run_replicated : t -> Buffer.t iarray iarray @ local -> Buffer.t array array

  (** Arguments are in parameter-index order and must belong to the compiling client.
      Results are in tuple order, or a singleton for [Computation.build]. Executables and
      input buffers can be reused across runs. Array elements are GC-managed. Use
      [run_owned], [run_in] or [run_map] for prompt release. *)
  val run : t -> Buffer.t array -> Buffer.t array

  (** As [run], without copying the input array. Accepts stack-allocated arguments. *)
  val run_iarray : t -> Buffer.t iarray @ local -> Buffer.t array

  (** Get independent owners in tuple order. Pattern match on the list to borrow, transfer
      or release the individual outputs. *)
  val run_owned : t -> Buffer.t iarray @ local -> Buffer.t list @ unique

  type argument =
    | Borrow of Buffer.t @@ aliased
    | Donate of Buffer.t

  (** [Donate b] consumes a unique handle, including if execution fails. PJRT may reuse
      the storage for the paired output. Shared, repeated and unpaired inputs are
      protected. [Borrow b] always preserves [b]. Pattern match on the returned list as
      for [run_owned]. *)
  val run_donating : t -> argument list @ local unique -> Buffer.t list @ unique

  (** Submit with the ownership rules of [run_donating] and return without waiting for
      execution to finish. PJRT may limit the number of outstanding submissions. Results
      can immediately be borrowed, donated to another execution, retained or released.
      Submission errors raise here. [Buffer.await_ready] and host copies report deferred
      execution errors, including those from earlier steps in a chain. Releasing a buffer
      alone does not check for errors. *)
  val run_donating_async : t -> argument list @ local unique -> Buffer.t list @ unique

  (** As [run_replicated], consuming donated inputs as in [run_donating]. PJRT permits
      donation of a parameter only if every local replica can donate it. Every [Donate]
      handle is consumed even if a replica fails validation. *)
  val run_replicated_donating
    :  t
    -> argument list list @ local unique
    -> Buffer.t list list @ unique

  (** Submit all local replicas and return without waiting. Waiting for any output checks
      the execution status of every local replica. *)
  val run_replicated_donating_async
    :  t
    -> argument list list @ local unique
    -> Buffer.t list list @ unique

  (** Register every output with the scope. Use [Buffer.retain] to keep selected results.
      Inputs are borrowed for the duration of execution. *)
  val run_in
    :  Buffer.scope @ local
    -> t
    -> Buffer.t iarray @ local
    -> Buffer.t iarray @ local

  (** Release scoped inputs as soon as execution finishes. For each output in order, call
      [f] with its index and a borrowed buffer, then release it. An exception releases all
      remaining outputs. [Buffer.retain] can keep an independent owner beyond the
      callback. With [~donate_inputs:true], inputs owned by the fresh input scope may be
      donated after the callback returns. Inputs supplied from outside that scope are
      borrowed. *)
  val run_map
    :  ?donate_inputs:bool
    -> t
    -> inputs:(Buffer.scope @ local -> Buffer.t iarray @ local) @ local once
    -> f:(int -> Buffer.t @ local -> 'a) @ local
    -> 'a iarray
end
