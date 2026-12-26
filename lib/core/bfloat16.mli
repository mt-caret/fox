(** A bfloat16 scalar. Tensors store these bits in unsigned 16-bit Bigarrays. *)

open! Core

type t = private int [@@deriving sexp_of]

val of_bits_exn : int -> t
val to_bits : t -> int

(** Round to nearest, ties to even. Preserve infinities, signed zero and NaNs. *)
val of_float32 : float32 -> t

val to_float32 : t -> float32
val of_float : float -> t
val to_float : t -> float
