(** A bfloat16 scalar. Tensors store these bits in unsigned 16-bit Bigarrays. *)

open! Core

(** Comparison, hashing and S-expressions use the numerical value. Use [to_bits] to
    distinguish signed zeroes and NaN payloads. *)
type t = private int [@@deriving compare, equal, hash, sexp]

val of_bits_exn : int -> t
val to_bits : t -> int

(** Round to nearest, ties to even. Preserve infinities, signed zero and NaNs. *)
val of_float32 : float32 -> t

val to_float32 : t -> float32

(** Rounds through Float32, so values near a Bfloat16 midpoint may round twice. *)
val of_float : float -> t

val to_float : t -> float
