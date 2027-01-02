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

module Linear_call : sig
  type t = private
    { residuals : Value.t list
    ; accumulate_into : int option
    ; apply :
        residuals:Value.t list
        -> accumulated:Value.t option
        -> Value.t list
        -> Value.t list
    }
end

(** One entry per multi-result call. In reverse mode [apply] runs once per live invocation
    after all its output cotangents have accumulated. *)
val record_call
  :  tangents:Value.t list
  -> residuals:Value.t list
  -> output_shapes:Shape.t Nonempty_list.t
  -> apply:(residuals:Value.t list -> Value.t list -> Value.t list)
  -> Value.t list

(** Like [record_call], respecting the primitive's forward sharing policy. *)
val record_primitive
  :  primitive:Primitive.t
  -> operands:Value.t iarray
  -> tangents:Value.t list
  -> shape:Shape.t
  -> accumulate_into:int option
  -> apply:
       (residuals:Value.t list
        -> accumulated:Value.t option
        -> Value.t list
        -> Value.t list)
  -> Value.t

module Linearization : sig
  type t =
    { primal_outputs : Value.t list
    ; expr : (Value.t, Linear_call.t) Expr.program
    ; blocks : int Expr.Var.Map.t (** the checkpoint that recorded each equation *)
    }
end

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
  -> Linearization.t

type scope

val current : unit -> scope

(** [is_known scope x] holds when [x] is independent of the unknown inputs of this partial
    evaluation, including unknowns from parent regions. Querying a value does not capture
    it in any region. *)
val is_known : scope -> Value.t -> bool

val primal : scope -> Value.t -> Value.t
val result : scope -> Value.t -> Value.t

(** A custom rule's primal can itself use regions. Lift only the known arguments through
    the current partial evaluator, leaving the surrounding AD handlers active. *)
val with_primal_control : f:(unit -> 'a) -> 'a

(** Differentiate inside the current transformation, binding any captured tangent as a new
    parameter. An entirely discrete output has no linearization. *)
val region
  :  scope
  -> Partial_value.t list
  -> f:(Value.t list -> Value.t list * Value.t list * Value_tree.Def.t)
  -> primals:Value.t list
     * linear:Linearization.t option
     * captures:Value.t list
     * locals:Value.On_id.Set.t

val remat : policy:[ `Recompute | `Save_products ] -> f:('a -> 'b) -> 'a -> 'b

(** Resolve deferred residuals on demand. Create once per invocation of the linear
    function or its transpose so replays never escape their evaluation context. *)
val materializer : unit -> Value.t -> Value.t
