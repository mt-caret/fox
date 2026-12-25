open! Core
open! Fox_core
module Dim = Dim
module Spec = Spec

(** Select the inputs to differentiate. For example, [%wrt? (model, _, _)] selects the
    model while keeping the other two arguments as runtime inputs. [get] extracts the
    selected values, [set] replaces them, and [spec] selects their matching dictionaries
    and shape contracts. *)
module Wrt : sig
  type ('a, 'p) t =
    { get : 'a -> 'p
    ; set : 'a -> 'p -> 'a
    ; spec : 'a Spec.t -> 'p Spec.t
    }

  val all : ('a, 'a) t
end

module Fn : sig
  type 'f t

  type signature =
    { name : string
    ; input : Spec.Schema.t
    ; output : Spec.Schema.t
    ; requires : (Dim.t * Dim.t) list
    }
  [@@deriving sexp_of]

  val create
    :  ?requires:(Dim.t * Dim.t) list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> ('a -> 'b)
    -> ('a -> 'b) t

  val input : ('a -> 'b) t -> 'a Spec.t
  val output : ('a -> 'b) t -> 'b Spec.t
  val signature : 'f t -> signature

  (** Check the contract in a fresh dimension environment and run the body under the
      caller's effect handler. *)
  val call : ('a -> 'b) t -> 'a -> 'b

  val trace : ('a -> 'b) t -> in_tree_def:Value_tree.Def.t -> Value.t Expr.t
end

(** Uses the existing XLA cache. Contracts are checked on every trace. *)
val jit : ?print_hlo:bool -> ('a -> 'b) Fn.t -> 'a -> 'b

val jvp : ('a -> 'b) Fn.t -> ('a * 'a -> 'b * 'b) Fn.t

(** Takes a primal and output cotangent and returns the value and input cotangent. *)
val vjp : ('a -> 'b) Fn.t -> ('a * 'b -> 'b * 'a) Fn.t

val grad_and_value
  :  wrt:('a, 'p) Wrt.t
  -> ('a -> Value.t) Fn.t
  -> ('a -> Value.t * 'p) Fn.t

val grad : wrt:('a, 'p) Wrt.t -> ('a -> Value.t) Fn.t -> ('a -> 'p) Fn.t
