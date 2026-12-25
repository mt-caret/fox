open! Core
open! Fox_core
module Dim = Dim
module Spec = Spec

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

(** Returns the float scalar result and the gradient of every explicit input. To hold a
    value fixed, capture it in a local [let%fox] binding. *)
val grad_and_value : ('a -> Value.t) Fn.t -> ('a -> Value.t * 'a) Fn.t

(** Like [grad_and_value], returning only the gradient with the input's structure. *)
val grad : ('a -> Value.t) Fn.t -> ('a -> 'a) Fn.t
