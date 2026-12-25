open! Core
open! Fox_core
module Dim = Dim
module Spec = Spec

module Fn : sig
  (** The first type describes the tupled input and result. The second describes the
      ordinary OCaml function exposed by [@fox], including argument labels. *)
  type ('f, 'call) with_call

  type 'f t = ('f, 'f) with_call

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

  (** Used by [let%fox] to pack curried arguments and check intermediate shapes in the
      current call's dimension environment. *)
  type check_shape = Value.t Spec.t -> Value.t -> Value.t

  val create_with_call
    :  ?requires:(Dim.t * Dim.t) list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> curry:(('a -> 'b) -> 'call)
    -> (check_shape:check_shape -> 'a -> 'b)
    -> ('a -> 'b, 'call) with_call

  (** Keep the checked function and its specs, using a single tupled argument even when
      accessed through [@fox]. *)
  val tupled : ('a -> 'b, _) with_call -> ('a -> 'b) t

  (** The checked OCaml function used by [(f [@fox])]. *)
  val curried : ('a -> 'b, 'call) with_call -> 'call

  val input : ('a -> 'b, _) with_call -> 'a Spec.t
  val output : ('a -> 'b, _) with_call -> 'b Spec.t
  val signature : ('f, _) with_call -> signature

  (** Check the contract in a fresh dimension environment and run the body under the
      caller's effect handler. *)
  val call : ('a -> 'b, _) with_call -> 'a -> 'b

  val trace : ('a -> 'b, _) with_call -> in_tree_def:Value_tree.Def.t -> Value.t Expr.t
end

(** Compile with the labels and currying of the declaration. Contracts are checked on
    every trace, and compiled XLA executables are cached. *)
val jit : ?print_hlo:bool -> ('a -> 'b, 'call) Fn.with_call -> 'call

(** Like [jit], taking one input in the same form as [Fn.call]. Multiple arguments form a
    tuple in declaration order, preserving labels. *)
val jit_uncurried : ?print_hlo:bool -> ('a -> 'b, _) Fn.with_call -> 'a -> 'b

val jvp : ('a -> 'b, _) Fn.with_call -> ('a * 'a -> 'b * 'b) Fn.t

(** Takes a primal and output cotangent and returns the value and input cotangent. *)
val vjp : ('a -> 'b, _) Fn.with_call -> ('a * 'b -> 'b * 'a) Fn.t

(** Returns the float scalar result and the gradient of every explicit input. To hold a
    value fixed, capture it in a local [let%fox] binding. *)
val grad_and_value : ('a -> Value.t, _) Fn.with_call -> ('a -> Value.t * 'a) Fn.t

(** Like [grad_and_value], returning only the gradient with the input's structure. *)
val grad : ('a -> Value.t, _) Fn.with_call -> ('a -> 'a) Fn.t
