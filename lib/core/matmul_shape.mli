(** Shapes shared by inference, eager multiplication and transposition of matmul. *)

open! Core

type t = private
  { lhs : int iarray
  ; rhs : int iarray
  ; matrix_output : int iarray
  ; output : int iarray
  }

(** [lhs], [rhs] and [matrix_output] include the temporary row or column axis of a vector
    operand. [output] omits those axes. *)
val create : lhs:int iarray -> rhs:int iarray -> (t, string) Result.t

val create_exn : lhs:int iarray -> rhs:int iarray -> t
