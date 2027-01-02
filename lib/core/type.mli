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

  (** The floating-point precision of [t]. Raises for booleans and integers. *)
  val float_exn : t -> Precision.t
end
