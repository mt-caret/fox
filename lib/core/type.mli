open! Core

(** [Float] stores IEEE binary64 values and [Float32] stores IEEE binary32 values. Both
    use OCaml [float] at the scalar interface. *)
type _ t =
  | Float : float t
  | Float32 : float t
  | Bool : bool t
  | Int64 : int64 t
[@@deriving sexp_of]

val type_equal_id : 'a t -> 'a Type_equal.Id.t

module Packed : sig
  type 'a typed := 'a t
  type t = T : 'a typed -> t [@@deriving enumerate, equal, compare, hash, sexp]

  (** The floating-point witness of [t]. Raises for booleans and integers. *)
  val float_exn : t -> float typed
end
