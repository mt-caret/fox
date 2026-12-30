open! Core
open! Ox_kernel

type t = Value0.t = private
  | T :
      { value : 'a
      ; type_id : 'a Type_equal.Id.t
      ; shape : Shape.t
      ; id : Id.t
      }
      -> t
[@@deriving sexp_of]

(** Wrap a custom value. Device buffers must be created through [Private.of_buffer].
    Passing the type ID extracted from a device value raises [Invalid_argument]. *)
val create : value:'a -> type_id:'a Type_equal.Id.t -> shape:Shape.t -> t

val dims : t -> int iarray
val type_ : t -> Type.Packed.t
val shape : t -> Shape.t
val coerce : t -> type_id:'a Type_equal.Id.t -> 'a option
val coerce_exn : t -> type_id:'a Type_equal.Id.t -> 'a

(** Describes a single float64 input. For a different element type use
    [Value_tree.Def.leaf_of_shape]. *)
val tree_def : dims:int iarray -> Value_tree.Def.t

val of_typed_tensor : 'a Tensor.Typed.t -> t
val of_tensor : Tensor.t -> t

(** Create a rank-one Int64 tensor of indices. *)
val indices : int iarray -> t

(** Reading a device value copies it to a fresh host tensor. *)
val to_typed_tensor_exn : 'a Type.t -> t -> 'a Tensor.Typed.t

val to_tensor_exn : t -> Tensor.t

(** Unboxed scalar constructors and readers. Each reader requires a rank-zero tensor of
    the corresponding element type. *)
val of_f32 : f32 -> t

val of_f64 : f64 -> t
val of_i64 : i64 -> t
val to_f32_exn : t -> f32
val to_f64_exn : t -> f64
val to_i64_exn : t -> i64

(** Create a scalar from an OCaml [float]. The default is [Float] (float64).
    [~type_:Float32] rounds to single precision. *)
val of_float : ?type_:Type.Precision.t -> float -> t

val of_float32 : float32 -> t
val of_bfloat16 : Bfloat16.t -> t
val to_bfloat16_exn : t -> Bfloat16.t

(** Read a [Float32] scalar. Other element types raise. *)
val to_float32_exn : t -> float32

(** Read a [Float], [Float32] or [Bfloat16] scalar as an OCaml float. *)
val to_float_exn : t -> float

val to_string : t -> string

include Treeable.S with type t := t
include Operators_intf.S with type t := t

(** [stop_gradient x] returns [x] unchanged. Forward and reverse differentiation treat
    this use of [x] as constant, including in higher derivatives. *)
val stop_gradient : t -> t

module Tuple2 : sig
  include Treeable.S with type t = t * t

  val tree_def : dims1:int iarray -> dims2:int iarray -> Value_tree.Def.t
end

module On_id : Comparable.S_plain with type t := t

(** Storage hooks for backends that keep values off the host. *)
module Private : sig
  module Backend : sig
    type 'a t

    (** Create one descriptor per backend. Both callbacks borrow the payload. [shape] runs
        when wrapping a buffer. [download] must return a fresh host tensor with the
        declared shape and element type. *)
    val create
      :  shape:('a @ local -> Shape.t)
      -> download:('a @ local -> Tensor.t)
      -> 'a t
  end

  val of_buffer : 'a Backend.t -> 'a -> t
  val is_device : t -> bool

  (** Reject traced values when a host tensor or device buffer is required. Does not
      download device data. *)
  val check_concrete : t -> unit

  (** Returns [None] for a host value. A different backend raises [Invalid_argument], even
      when both descriptors use the same payload type. *)
  val buffer : 'a Backend.t -> t -> 'a option
end

module With_tangent : Treeable.S with type t = value:t * tangent:t
module With_gradient : Treeable.S with type t = value:t * gradient:t
