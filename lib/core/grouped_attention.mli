open! Core

type 'a projections =
  { query : 'a
  ; key : 'a
  ; value : 'a
  }
[@@deriving sexp_of, compare, hash, quickcheck]

(** [starts] marks the first token in each packed document. The budget of
    [batch * slots_per_row] documents is shared across the entire batch. *)
type 'a documents =
  { starts : 'a
  ; slots_per_row : int
  }
[@@deriving sexp_of, compare, hash, quickcheck]

(** [Tangent] is the linear equation transposed by reverse mode. The CUDA backend
    implements the resulting [Backward] operations together, using shared statistics from
    the forward pass. *)
type 'a pass =
  | Forward
  | Tangent of 'a projections
  | Backward of
      { cotangent : 'a
      ; wrt : [ `Query | `Key | `Value ]
      }
[@@deriving sexp_of, compare, hash, quickcheck]

type 'a t =
  { inputs : 'a projections
  ; documents : 'a documents option
  ; window : int option
  ; pass : 'a pass
  }
[@@deriving sexp_of, compare, hash, quickcheck]

val map : 'a t -> f:('a -> 'b) -> 'b t
val operands : 'a t -> 'a list
val infer_shape : Shape.t t -> Shape.t Or_error.t
