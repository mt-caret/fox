open! Core
module Grouped_attention = Grouped_attention

module Layer_norm = struct
  type kind =
    | Layer
    | Rms
  [@@deriving sexp_of, compare, hash, quickcheck]

  let name = function
    | Layer -> "layer_norm"
    | Rms -> "rms_norm"
  ;;

  let requires_cuda kind =
    invalid_arg [%string "Fox.fused_%{name kind}: requires a CUDA jit"]
  ;;

  type 'a pass =
    | Forward
    | Tangent of
        { input : 'a
        ; weight : 'a
        }
    | Backward of
        { cotangent : 'a
        ; skip : 'a option
        ; wrt : [ `Input | `Weight ]
        }
  [@@deriving sexp_of, compare, hash, quickcheck]

  let map pass ~f =
    match pass with
    | Forward -> Forward
    | Tangent { input; weight } -> Tangent { input = f input; weight = f weight }
    | Backward { cotangent; skip; wrt } ->
      Backward { cotangent = f cotangent; skip = Option.map skip ~f; wrt }
  ;;
end

module Quartet = struct
  type 'a pass =
    | Forward
    | Tangent of
        { input : 'a
        ; weight : 'a
        }
    | Backward of
        { cotangent : 'a
        ; wrt : [ `Input | `Weight ]
        }
  [@@deriving sexp_of, compare, hash, quickcheck]

  let map pass ~f =
    match pass with
    | Forward -> Forward
    | Tangent { input; weight } -> Tangent { input = f input; weight = f weight }
    | Backward { cotangent; wrt } -> Backward { cotangent = f cotangent; wrt }
  ;;
end

module Fp8 = struct
  type format =
    [ `E4m3fn
    | `E5m2
    ]
  [@@deriving sexp_of, compare, hash]

  let valid_scale scale =
    let valid x =
      let x = Float32.of_float x in
      Float32.is_finite x && Float32.(x > 0.s)
    in
    valid scale && valid (1. /. scale)
  ;;

  let unsupported () =
    invalid_arg
      "Fox_nn.fp8_linear: gradient_scale supports only first-order reverse mode. Omit \
       gradient_scale for forward or higher derivatives."
  ;;
end

module type S = sig
  type t

  (** A scalar in the floating-point precision of the given tensor. Binary arithmetic,
      comparisons, and matrix multiplication require matching precisions. *)
  val scalar_like : t -> float -> t

  (** Explicit conversion preserves dimensions. Float-to-integer conversion truncates
      toward zero, saturates on overflow and converts NaN to zero. Nonzero elements
      convert to true. Only casts between floats propagate derivatives. *)
  val cast : t -> 'a Type.t -> t

  (** Operations on the global replica axis and its named groups. Every replica must
      execute the same collectives in the same order. Eager execution and ordinary [jit]
      have one replica, so [psum] and [pmean] are identities and [axis_index ()] is zero. *)
  module Parallel : sig
    (** The global number of replicas, known while tracing. *)
    val axis_size : unit -> int

    (** The zero-based global replica number as a scalar Int64. *)
    val axis_index : unit -> t

    (** Elementwise sum of a numeric tensor across replicas. All replicas receive the
        result, with the input shape and type. Bfloat16 sums accumulate in Float32. The
        transpose is another [psum]. *)
    val psum : t -> t

    (** Elementwise mean of a floating-point tensor across replicas. The result has the
        input shape and type. Bfloat16 sums and division use Float32. The transpose is
        another [pmean]. *)
    val pmean : t -> t

    (** Stack the values from every replica, in global replica order. Every replica
        receives a tensor with a new leading dimension of length [axis_size ()]. Its
        transpose is [psum_scatter]. *)
    val all_gather : t -> t

    (** Sum a numeric tensor across replicas and return row [axis_index ()] of the sum,
        removing the leading dimension. Its length must equal [axis_size ()]. Bfloat16
        sums accumulate in Float32. Its transpose is [all_gather]. *)
    val psum_scatter : t -> t

    (** Operations on a named mesh axis. Other coordinates stay fixed. The mesh must cover
        every global replica, including those on other processes. Each group's rank order
        follows [Mesh.Axis.groups]. *)
    module Group : sig
      (** The zero-based coordinate on this axis, as an Int64 scalar. *)
      val axis_index : axis:Mesh.Axis.t -> unit -> t

      (** Reduce within each group. As for the global reductions, Bfloat16 inputs
          accumulate in Float32 before the result is rounded. *)
      val psum : axis:Mesh.Axis.t -> t -> t

      val pmean : axis:Mesh.Axis.t -> t -> t

      (** Stack one row per member in rank order. Its transpose is [psum_scatter].

          By default a checkpoint retains a needed result. With [~replay_in_remat:true],
          it can keep the input shard instead and repeat this gather in the pullback.
          Every worker must use the same checkpoint policy and trace the same collective
          order. This flag does not affect other collectives. *)
      val all_gather : ?replay_in_remat:bool -> axis:Mesh.Axis.t -> t -> t

      (** Sum within each group and return the row indexed by [axis_index], dropping the
          leading axis. Its length must equal [Mesh.Axis.size axis]. *)
      val psum_scatter : axis:Mesh.Axis.t -> t -> t

      (** [targets.:(i)] is the destination of rank [i], or [None] for no send. Each
          destination may occur at most once. Unmatched receivers get zeros. The transpose
          reverses the sends. *)
      val ppermute : axis:Mesh.Axis.t -> targets:int option iarray -> t -> t

      (** Split each operand evenly over group members along [split_axis]. Rank [i]
          receives block [i] from every member, concatenated in rank order along
          [concat_axis]. Tensor axes may coincide and count from the end when negative.
          Swapping them gives both the transpose and the inverse. *)
      val all_to_all : axis:Mesh.Axis.t -> split_axis:int -> concat_axis:int -> t -> t
    end
  end

  (** Backend-specific primitives used by higher-level layers and transformations. *)
  module For_backend : sig
    val custom : primitive:Primitive.t -> operands:t iarray -> t
    val scaled_e4m3fn : t -> factor:float -> t
    val scaled_e5m2 : t -> factor:float -> t

    (** A marker in a linearized program. Only the transpose interprets this request. *)
    val fp8_pullback : t -> format:Fp8.format -> scale:float -> t

    val soft_cap : t -> limit:float -> part:[ `Value | `Slope ] -> t
    val online_log_softmax : t -> t

    (** The histogram of [ids] partitions the rows into contiguous runs in ascending group
        order. The matrices must already have this order. *)
    val ragged_dot
      :  lhs:t
      -> rhs:t
      -> ids:t
      -> groups:int
      -> mode:[ `Matmul | `Matmul_transposed | `Outer_sum ]
      -> t

    val fused_qkv
      :  t
      -> cos:t
      -> sin:t
      -> eps:float
      -> query_scale:float
      -> pass:[ `Forward | `Tangent of t | `Backward of t ]
      -> t

    val fused_attention
      :  t
      -> seed:t
      -> rate:float
      -> window:int option
      -> pass:[ `Forward | `Tangent of t | `Backward of t ]
      -> t

    val fused_grouped_attention : t Grouped_attention.t -> t

    val fused_layer_norm
      :  t
      -> kind:Layer_norm.kind
      -> weight:t
      -> eps:float
      -> pass:t Layer_norm.pass
      -> t

    val quartet_linear : key:t -> weight:t -> pass:t Quartet.pass -> t -> t
  end

  (** [random_bits ~dims key] draws an Int64 tensor from SplitMix64, starting at the
      scalar Int64 seed [key]. The stream fills the tensor in row-major order. Reusing the
      same key reproduces the same bits. *)
  val random_bits : dims:int iarray -> t -> t

  (** For numeric inputs, return the Int64 index of the first maximum on [dim]. If a slice
      contains NaNs, return the first NaN's index. [dim] must be nonempty. *)
  val argmax : ?keep_dims:bool -> t -> dim:int -> t

  (** Stable numeric sorting. NaNs sort after numbers in ascending order, before numbers
      in descending order. [argsort] returns the Int64 permutation. *)
  val argsort : ?descending:bool -> t -> dim:int -> t

  val sort : ?descending:bool -> t -> dim:int -> t

  (** The [k] largest values and their Int64 indices, in stable descending order. The
      default axis is the last. The JIT currently sorts the full axis before selecting the
      first [k] entries, even when [k] is small. *)
  val top_k : ?dim:int -> t -> k:int -> values:t * indices:t

  (** [neg], [add], [sub], [mul], comparisons, extrema and [sum] also accept Int64 inputs.
      Integer arithmetic wraps modulo 2^64. *)
  val neg : t -> t

  val sin : t -> t
  val cos : t -> t
  val sqrt : t -> t
  val exp : t -> t
  val log : t -> t
  val sigmoid : t -> t
  val tanh : t -> t
  val erf : t -> t

  (** Round a Float32 tensor to E4M3FN and return the values as Float32. Ties round to
      even. Saturate infinities and outliers at ±448 and preserve NaNs. The derivative of
      rounding is defined as zero everywhere. *)
  val round_e4m3fn : t -> t

  (** Like [round_e4m3fn], with the E5M2 range ±57,344 and two fraction bits. The smallest
      positive subnormal is 2^-16. *)
  val round_e5m2 : t -> t

  (** Exact Gaussian error linear unit. *)
  val gelu : t -> t

  val silu : t -> t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t

  (** Elementwise extrema on equally shaped numeric tensors. Ties split the derivative
      equally between the two operands. *)
  val maximum : t -> t -> t

  val minimum : t -> t -> t
  val eq : t -> t -> t
  val gt : t -> t -> t
  val lt : t -> t -> t

  (** Choose elementwise between tensors of the same shape and type. [mask] must be a
      boolean tensor of that shape or a scalar boolean. *)
  val select : mask:t -> on_true:t -> on_false:t -> t

  (** Multiplies matrices on their last two axes. Leading axes broadcast from the right. A
      vector on the left acts as a row, and one on the right as a column. The temporary
      axes are removed from the result, so two vectors give a scalar.

      [out_type] defaults to the input type. Bfloat16 operands may also request
      [~out_type:(T Float32)] to keep the Float32 accumulation result. In this case
      differentiation performs the tangent products in Float32, and a reverse-mode
      gradient for a Bfloat16 operand rounds to Bfloat16.

      Reverse mode contracts all batch dimensions together for an operand shared across
      the batch. This can change floating-point reduction order. In particular Bfloat16
      rounds the final gradient once. Use [broadcast] explicitly before [matmul] to round
      each batch element's gradient before summing.

      [precision] defaults to [`Default]. It controls the XLA dot in both the forward and
      differentiated computations. Eager and Torch execution use their usual arithmetic
      for all settings. *)
  val matmul : ?precision:Matmul_precision.t -> ?out_type:Type.Packed.t -> t -> t -> t

  (** Swaps the final two axes, preserving any leading batch axes. Requires rank >= 2. *)
  val transpose : t -> t

  (** Zero-pad each axis by its explicit pair of (before, after) widths. *)
  val pad : t -> padding:(before:int * after:int) iarray -> t

  (** Channels-last cross-correlation. Input layouts are [batch, length, channels] and
      [batch, height, width, channels]. Kernel layouts are [width, in, out] and
      [height, width, in, out]. Padding is applied before and after each spatial axis. The
      default performs valid convolution, with stride and dilation one. A kernel that does
      not fit yields an empty output axis. Convolution gathers the input windows into a
      matrix, so overlapping windows can store multiple copies of each input element. *)
  val conv1d
    :  ?stride:int
    -> ?dilation:int
    -> ?padding:(before:int * after:int)
    -> t
    -> kernel:t
    -> t

  val conv2d
    :  ?stride:(height:int * width:int)
    -> ?dilation:(height:int * width:int)
    -> ?padding:(height:(before:int * after:int) * width:(before:int * after:int))
    -> t
    -> kernel:t
    -> t

  (** Channels-last valid pooling. The default stride equals the window. Both max pools
      split the derivative equally among tied maxima in each window, like [max]. *)
  val max_pool1d : ?stride:int -> t -> window:int -> t

  val avg_pool1d : ?stride:int -> t -> window:int -> t

  val max_pool2d
    :  ?stride:(height:int * width:int)
    -> t
    -> window:(height:int * width:int)
    -> t

  val avg_pool2d
    :  ?stride:(height:int * width:int)
    -> t
    -> window:(height:int * width:int)
    -> t

  (** [permute t ~axes] takes output axis [i] from input axis [axes.:(i)]. [axes] must
      list each zero-based input axis exactly once. *)
  val permute : t -> axes:int iarray -> t

  val reshape : t -> dims:int iarray -> t

  (** [slice x ~dim ~start ~stop] takes the half-open interval from [start] to [stop] on
      one axis, preserving rank. Requires [0 <= start <= stop <= size]. For all indexing
      operations, negative [dim] counts from the end. *)
  val slice : t -> dim:int -> start:int -> stop:int -> t

  (** [update_slice base ~dim ~start ~update] overwrites a slice in a copy of [base].
      [update] must match the type and shape of [base] except along [dim], where its
      length [n] must be positive and at most the axis size. [start] is a scalar Int64
      tensor, checked by default against [0 <= start <= size - n]. With index checks
      disabled the start is clamped to that interval before copying all [n] slices. *)
  val update_slice : t -> dim:int -> start:t -> update:t -> t

  (** Concatenate along [dim]. All types, ranks and other dimensions must match. *)
  val concat : t Nonempty_list.t -> dim:int -> t

  (** [gather x ~dim ~indices] replaces axis [dim] of [x] with the dimensions of the
      [Int64] tensor [indices]. Scalar indices remove the axis. Indices can repeat and
      must be in the range [0 <= i < size] of the selected axis. By default, out-of-bounds
      indices raise [Invalid_argument] at execution. The underlying primitive clamps each
      index to the nearest valid position on a nonempty axis. *)
  val gather : t -> dim:int -> indices:t -> t

  (** Choose a different index for each output position. [indices] matches the input shape
      except along [dim]. The output has the shape of [indices], with the same bounds
      checks as [gather]. *)
  val take_along_axis : t -> dim:int -> indices:t -> t

  (** The transpose of [take_along_axis]. Sum float updates into a zero tensor of length
      [size] on [dim], accumulating at repeated indices. Updates and indices must have
      identical shapes. *)
  val scatter_add_along_axis : t -> dim:int -> indices:t -> size:int -> t

  (** The transpose of [gather]. Add float updates to a zero tensor of length [size] along
      output axis [dim], summing contributions at repeated indices. The update shape must
      be the result of gathering from that output with the same [Int64] indices. Negative
      [dim] counts from the end of the output. As for [gather], indices outside
      [0 <= i < size] raise [Invalid_argument] by default. The primitive clamps them to
      the nearest valid position on a nonempty axis. *)
  val scatter_add : t -> dim:int -> indices:t -> size:int -> t

  (** [index_add base ~dim ~indices ~updates] adds slices to a copy of [base]. [updates]
      has the shape and type of [gather base ~dim ~indices], with the same bounds checks
      and clamping as [gather]. Backends may combine repeated updates in different orders
      or use wider accumulators. For many repeated Bfloat16 contributions, reduce them in
      Float32 first. *)
  val index_add : t -> dim:int -> indices:t -> updates:t -> t

  (** Inclusive cumulative sums along one axis, preserving shape and dtype. Prefixes are
      computed in parallel stages, so floating-point rounding can differ from a
      left-to-right scan. *)
  val cumsum : t -> dim:int -> t

  (** Bfloat16 [sum], [mean], [var], [scatter_add] and [scatter_add_along_axis] accumulate
      in Float32, rounding the result to Bfloat16. *)
  val sum : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t

  (** Reduce numeric tensors over the specified dimensions (all by default). Ties split
      the derivative equally among all occurrences of the extremum. On empty slices, [max]
      returns negative infinity and [min] returns positive infinity for floats, or the
      smallest and largest Int64 values for integers. *)
  val max : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t

  val min : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t

  (** [mean], [var] and [std] return NaN for each empty reduction slice. A zero length on
      an unreduced axis yields an empty result. *)
  val mean : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t

  val var
    :  ?dims:[ `Just of int Nonempty_list.t | `All ]
    -> ?keep_dims:bool
    -> ?correction:bool
    -> t
    -> t

  val std
    :  ?dims:[ `Just of int Nonempty_list.t | `All ]
    -> ?keep_dims:bool
    -> ?correction:bool
    -> t
    -> t

  val softmax : dim:int -> t -> t

  (** Compute log probabilities directly to avoid underflow. *)
  val log_softmax : t -> dim:int -> t

  (** Compute the log of the sum of exponentials over [dims] (all axes by default), using
      a stable shift. Empty slices give negative infinity with a zero tangent. *)
  val logsumexp
    :  ?dims:[ `Just of int Nonempty_list.t | `All ]
    -> ?keep_dims:bool
    -> t
    -> t

  val broadcast : t -> dims:int iarray -> t
  val scale : t -> float -> t

  module O : sig
    val ( ~- ) : t -> t
    val ( + ) : t -> t -> t
    val ( - ) : t -> t -> t
    val ( * ) : t -> t -> t
    val ( / ) : t -> t -> t
    val ( = ) : t -> t -> t
    val ( > ) : t -> t -> t
    val ( < ) : t -> t -> t
  end
end
