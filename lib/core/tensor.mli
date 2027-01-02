(** A multi-dimensional array of values *)

open! Core
open! Ox_kernel

module Typed : sig
  type 'a t [@@deriving sexp_of]

  val type_ : 'a t -> 'a Type.t
  val type_equal_id : 'a Type_equal.Id.t -> 'a t Type_equal.Id.t
  val dims : 'a t -> int iarray
  val shape : 'a t -> Shape.t
  val num_dims : 'a t -> int
  val length : 'a t -> int
  val item : 'a t -> 'a
  val get : 'a t -> int iarray -> 'a
  val set : 'a t -> int iarray -> 'a -> unit
  val fill : 'a t -> 'a -> unit
  val left_slice : 'a t -> indices:int iarray -> 'a t
  val sub_left : 'a t -> pos:int -> len:int -> 'a t
  val of_lit : 'a Type.t -> 'a -> 'a t
  val of_list : 'a Type.t -> 'a list -> 'a t

  (** [of_list2_exn l] creates a tensor from a list of rows. Raises if a non-rectangular
      list of lists are provided. *)
  val of_list2_exn : 'a Type.t -> 'a list list -> 'a t

  val create : 'a Type.t -> dims:int iarray -> 'a -> 'a t
  val init : 'a Type.t -> dims:int iarray -> f:(int iarray -> 'a) -> 'a t

  (** These constructors use [Float]. For example, use [create Float32 ~dims 0.0s] for a
      float32 tensor of zeros. *)
  val zeros : dims:int iarray -> float t

  val ones : dims:int iarray -> float t
  val arange : int -> float t
  val map : 'b Type.t -> 'a t -> f:('a -> 'b) -> 'b t
  val mapi : 'b Type.t -> 'a t -> f:(int iarray -> 'a -> 'b) -> 'b t

  (** When both inputs are floating-point tensors, their precision must match. *)
  val map2 : 'c Type.t -> 'a t -> 'b t -> f:('a -> 'b -> 'c) -> 'c t

  val iter : 'a t -> f:('a -> unit) -> unit
  val iteri : 'a t -> f:(int iarray -> 'a -> unit) -> unit
  val allclose : ?equal_nan:bool -> 'a t -> 'a t -> bool

  (** These specializations operate directly on the same storage as the boxed API. For
      example, [F32.get t index] returns an [f32] for a [float32 t]. Use [of_iarray] for
      unboxed literals since ordinary lists hold boxed values. *)

  [%%template:
  module type Unboxed := sig
    type t
    type elt : k

    val item : t -> elt [@@zero_alloc]
    val get : t -> int iarray @ local -> elt [@@zero_alloc]
    val set : t -> int iarray @ local -> elt -> unit [@@zero_alloc]
    val fill : t -> elt -> unit [@@zero_alloc]
    val of_lit : elt -> t
    val create : dims:int iarray -> elt -> t

    (** Fill by linear offset in row-major order without allocating an index per entry. *)
    val init_flat : dims:int iarray -> f:(int -> elt) @ local -> t

    (** [init_rows] calls [f ~row] once per row in order. The function it returns supplies
        the elements of that row from left to right. *)
    val init_rows
      :  rows:int
      -> columns:int
      -> f:(row:int -> (column:int -> elt) @ local) @ local
      -> t

    val init : dims:int iarray -> f:(int iarray -> elt) -> t
    val of_iarray : elt iarray -> t

    (** Copy all elements in row-major order, flattening the dimensions. *)
    val to_iarray : t -> elt iarray

    val map : t -> f:(elt -> elt) -> t
    val mapi : t -> f:(int iarray -> elt -> elt) -> t
    val map2 : t -> t -> f:(elt -> elt -> elt) -> t
    val iter : t -> f:(elt -> unit) -> unit
    val iteri : t -> f:(int iarray -> elt -> unit) -> unit
  end
  [@@kind k = (float32, float64, bits64)]

  module F32 : Unboxed [@kind float32] with type t = float32 t and type elt = f32
  module F64 : Unboxed [@kind float64] with type t = float t and type elt = f64
  module I64 : Unboxed [@kind bits64] with type t = int64 t and type elt = i64]
end

type t = T : 'a Typed.t -> t [@@deriving sexp_of]

val of_typed : 'a Typed.t -> t
val to_typed_exn : 'a Type.t -> t -> 'a Typed.t
val dims : t -> int iarray
val type_ : t -> Type.Packed.t
val shape : t -> Shape.t
val num_dims : t -> int
val length : t -> int
val item_exn : 'a Type.t -> t -> 'a
val get_exn : 'a Type.t -> t -> int iarray -> 'a
val left_slice : t -> indices:int iarray -> t
val sub_left : t -> pos:int -> len:int -> t
val init : 'a Type.t -> dims:int iarray -> f:(int iarray -> 'a) -> t

(** Copy equally shaped and typed host tensors into one tensor with an additional leading
    axis. The input must be nonempty. *)
val stack : t iarray -> t

val of_list : 'a Type.t -> 'a list -> t
val of_list2_exn : 'a Type.t -> 'a list list -> t
val of_lit : 'a Type.t -> 'a -> t

(** Convert an OCaml [float] to a scalar of the requested precision (default [Float]). *)
val of_float : ?type_:Type.Precision.t -> float -> t

val zeros : dims:int iarray -> t
val zeros_of_shape : Shape.t -> t

(** Compare tensors of the same shape and element type. Float32 comparisons have absolute
    tolerance [1e-6] and relative tolerance [1e-5]. Bfloat16 values must compare exactly,
    with matching NaNs accepted only if [equal_nan] is true. *)
val allclose : ?equal_nan:bool -> t -> t -> bool

(** A rank-one int64 tensor for indexing. *)
val indices : int iarray -> t

(** Raise [Invalid_argument] if an index is outside the interval [0 <= i < size]. *)
val check_indices_exn : t -> size:int -> unit

include Operators_intf.S with type t := t

val normal
  :  ?type_:Type.Precision.t
  -> ?mean:float
  -> ?std:float
  -> dims:int iarray
  -> rng:Splittable_random.t
  -> unit
  -> t

module With_shape : sig
  type nonrec t = t [@@deriving sexp_of]
end

module Just_shape : sig
  type nonrec t = t [@@deriving sexp_of]
end

module For_testing : sig
  (** Evaluate a raw operation with valid shapes and normalized axes. Out-of-bounds
      indices are clamped to the nearest endpoint. *)
  val eval_unchecked : t Op.t -> t
end

module Private : sig
  val primitive_backend : (t iarray -> t) Type_equal.Id.t

  (** An independent, bit-preserving snapshot if the tensor fits in [max_bytes]. *)
  val copy_if_small : t -> max_bytes:int -> t option

  val to_bigarray
    :  float Typed.t
    -> (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Genarray.t

  val to_float32_bigarray
    :  float32 Typed.t
    -> (float, Bigarray.float32_elt, Bigarray.c_layout) Bigarray.Genarray.t

  (** Raw bfloat16 bits. No conversion or allocation of a Float32 tensor. *)
  val to_bfloat16_bigarray
    :  Bfloat16.t Typed.t
    -> (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t

  val of_bfloat16_bigarray
    :  (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t
    -> Bfloat16.t Typed.t

  val to_char_bigarray
    :  bool Typed.t
    -> (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t

  val to_int64_bigarray
    :  int64 Typed.t
    -> (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Genarray.t

  val of_float_bigarray
    :  (float, Bigarray.float64_elt, Bigarray.c_layout) Bigarray.Genarray.t
    -> float Typed.t

  val of_float32_bigarray
    :  (float, Bigarray.float32_elt, Bigarray.c_layout) Bigarray.Genarray.t
    -> float32 Typed.t

  val of_char_bigarray
    :  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t
    -> bool Typed.t

  val of_int64_bigarray
    :  (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Genarray.t
    -> int64 Typed.t
end
