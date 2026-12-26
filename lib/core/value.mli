open! Core

type t = Value0.t = private
  | T :
      { value : 'a
      ; type_id : 'a Type_equal.Id.t
      ; shape : Shape.t
      ; id : Id.t
      }
      -> t
[@@deriving sexp_of]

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

(** Create a scalar from an OCaml [float]. The default is [Float] (float64).
    [~type_:Float32] rounds to single precision. *)
val of_float : ?type_:Type.Precision.t -> float -> t

val of_float32 : float32 -> t

(** Read a [Float32] scalar. Other element types raise. *)
val to_float32_exn : t -> float32

(** Read a [Float] or [Float32] scalar as an OCaml float. *)
val to_float_exn : t -> float

val to_string : t -> string

include Treeable.S with type t := t
include Operators_intf.S with type t := t

module Tuple2 : sig
  include Treeable.S with type t = t * t

  val tree_def : dims1:int iarray -> dims2:int iarray -> Value_tree.Def.t
end

module On_id : Comparable.S_plain with type t := t

(** Storage hooks for backends that keep values off the host. *)
module Private : sig
  type buffer = ..

  val of_buffer : shape:Shape.t -> buffer:buffer -> download:(unit -> Tensor.t) -> t
  val buffer : t -> buffer option
end
