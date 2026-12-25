open! Core

module Unary : sig
  type t =
    | Neg
    | Sin
    | Cos
    | Sqrt
    | Exp
    | Log
    | Sigmoid
  [@@deriving sexp, enumerate, compare, hash]
end

module Binary : sig
  type t =
    | Add
    | Sub
    | Mul
    | Div
    | Maximum
    | Minimum
    | Eq
    | Gt
    | Lt
  [@@deriving sexp, enumerate, compare, hash]
end

type 'value t =
  | Unary of Unary.t * 'value
  | Binary of Binary.t * 'value * 'value
  | Select of
      { mask : 'value
      ; on_true : 'value
      ; on_false : 'value
      }
  | Matmul of 'value * 'value
  | Transpose of 'value
  | Permute of
      { value : 'value
      ; axes : int iarray
      }
  | Sum of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Max of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Min of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Broadcast of
      { value : 'value
      ; dims : int iarray
      }
  | Reshape of
      { value : 'value
      ; dims : int iarray
      }
  | Slice of
      { value : 'value
      ; dim : int
      ; start : int
      ; stop : int
      }
  | Concat of
      { values : 'value Nonempty_list.t
      ; dim : int
      }
  | Gather of
      { value : 'value
      ; dim : int
      ; indices : int iarray
      }
  | Scatter_add of
      { value : 'value
      ; dim : int
      ; indices : int iarray
      ; size : int
      }
[@@deriving sexp_of, compare, hash]

val map : 'a t -> f:('a -> 'b) -> 'b t
val to_list : 'a t -> 'a list
val eval : (module Operators_intf.S with type t = 'a) -> 'a t -> 'a
val to_string : 'a t -> f:('a -> string) -> string
val transpose_axes : rank:int -> int iarray
val inverse_permutation_exn : int iarray -> int iarray

(** Check an axis against the rank of [dims] and resolve a negative axis. *)
val normalize_dim : int iarray -> int -> int Or_error.t

val infer_shape : Shape.t t -> Shape.t Or_error.t
val infer_shape_exn : Shape.t t -> Shape.t

module Make_operators (M : sig
    type 'a op := 'a t
    type t [@@deriving sexp_of]

    val of_float : float -> t
    val eval : t op -> t
    val shape : t -> Shape.t
  end) : Operators_intf.S with type t := M.t
