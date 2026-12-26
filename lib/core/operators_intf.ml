open! Core

module type S = sig
  type t

  (** A scalar in the floating-point precision of the given tensor. Binary arithmetic,
      comparisons, and matrix multiplication require matching precisions. *)
  val scalar_like : t -> float -> t

  val neg : t -> t
  val sin : t -> t
  val cos : t -> t
  val sqrt : t -> t
  val exp : t -> t
  val log : t -> t
  val sigmoid : t -> t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t

  (** Elementwise extrema on equally shaped float tensors. Ties split the derivative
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
      axes are removed from the result, so two vectors give a scalar. *)
  val matmul : t -> t -> t

  (** Swaps the final two axes, preserving any leading batch axes. Requires rank >= 2. *)
  val transpose : t -> t

  (** [permute t ~axes] takes output axis [i] from input axis [axes.:(i)]. [axes] must
      list each zero-based input axis exactly once. *)
  val permute : t -> axes:int iarray -> t

  val reshape : t -> dims:int iarray -> t

  (** [slice x ~dim ~start ~stop] takes the half-open interval from [start] to [stop] on
      one axis, preserving rank. Requires [0 <= start <= stop <= size]. For all indexing
      operations, negative [dim] counts from the end. *)
  val slice : t -> dim:int -> start:int -> stop:int -> t

  (** Concatenate along [dim]. All types, ranks and other dimensions must match. *)
  val concat : t Nonempty_list.t -> dim:int -> t

  (** [gather x ~dim ~indices] replaces axis [dim] of [x] with the dimensions of the
      [Int64] tensor [indices]. Scalar indices remove the axis. Indices can repeat and
      must be in the range [0 <= i < size] of the selected axis. By default, out-of-bounds
      indices raise [Invalid_argument] at execution. The underlying primitive clamps each
      index to the nearest valid position on a nonempty axis. *)
  val gather : t -> dim:int -> indices:t -> t

  (** The transpose of [gather]. Add float updates to a zero tensor of length [size] along
      output axis [dim], summing contributions at repeated indices. The update shape must
      be the result of gathering from that output with the same [Int64] indices. Negative
      [dim] counts from the end of the output. As for [gather], indices outside
      [0 <= i < size] raise [Invalid_argument] by default. The primitive clamps them to
      the nearest valid position on a nonempty axis. *)
  val scatter_add : t -> dim:int -> indices:t -> size:int -> t

  val sum : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t

  (** Reduce float tensors over the specified dimensions (all by default). Ties split the
      derivative equally among all occurrences of the extremum. On empty slices, [max]
      returns negative infinity and [min] returns positive infinity. *)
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
