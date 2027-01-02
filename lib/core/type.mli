open! Core

(** [Float] and [Float32] use OxCaml's binary64 and binary32 scalar types respectively. *)
type _ t =
  | Float : float t
  | Float32 : float32 t
  | Bfloat16 : Bfloat16.t t
  | Bool : bool t
  | Int64 : int64 t
[@@deriving sexp_of]

val type_equal_id : 'a t -> 'a Type_equal.Id.t

(** Output precision for constructors that take a host [float] or sample a distribution. *)
module Precision : sig
  type t =
    | Float
    | Float32
    | Bfloat16
end

module Packed : sig
  type 'a typed := 'a t
  type t = T : 'a typed -> t [@@deriving enumerate, equal, compare, hash, sexp]

  (** Integer and floating-point types support addition. *)
  val is_numeric : t -> bool

  val is_float : t -> bool

  (** The floating-point precision of [t]. Raises for booleans and integers. *)
  val float_exn : t -> Precision.t

  (** [`Native] covers Float and Float32 products. A Bfloat16 product may return Bfloat16
      or widen its result to Float32. Both operands must have the same [input] type. *)
  type matmul_result =
    [ `Native
    | `Bfloat16
    | `Bfloat16_to_float32
    ]

  (** [None] means the input or requested result type is unsupported. *)
  val matmul_result : input:t -> out_type:t option -> matmul_result option

  (** For use after shape checking. *)
  val matmul_result_exn : input:t -> out_type:t option -> matmul_result
end
