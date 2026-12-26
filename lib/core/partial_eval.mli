open! Core

module Partial_value : sig
  (** A value during partial evaluation: either fully [Known], or an [Unknown] standing
      for a traced variable. *)
  type t =
    | Known of Value.t
    | Unknown of Expr.Var.t
  [@@deriving sexp_of]

  val shape : t -> Shape.t
end

type linearization =
  { primal_outputs : Value.t list
  ; expr : Value.t Expr.t
  ; checkpointed : bool
  }

(** Partially evaluates [f] over [inputs]: [Known] inputs are computed through while
    [Unknown] inputs are traced, yielding an [Expr.t] capturing the traced
    (unknown-dependent) part of the computation.

    [f] returns [(known_outputs, traced_outputs, out_tree_def)]. [known_outputs] must not
    depend on any [Unknown] input; they are returned evaluated. Every one of
    [traced_outputs] becomes a return value of the [Expr.t] (as a constant if it does not
    depend on an [Unknown] input), so the expression's return values line up one-to-one
    with [traced_outputs]. Raises if [traced_outputs] is empty. *)
val partially_apply_expr_flat
  :  Partial_value.t list
  -> f:(Value.t list -> Value.t list * Value.t list * Value_tree.Def.t)
  -> linearization

val remat : f:('a -> 'b) -> 'a -> 'b

(** Resolve deferred residuals on demand. Create once per invocation of the linear
    function or its transpose so replays never escape their evaluation context. *)
val materializer : unit -> Value.t -> Value.t
