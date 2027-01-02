open! Core

(** The tracer behind [build_expr]. Under [handle], each [Op] effect is recorded as an
    equation over fresh variables, and the constants it touches are hoisted (deduplicated
    by identity) into named const-vars. *)
type t

val create : unit -> t
val fresh_var : t -> shape:Shape.t -> Expr.Var.t
val value_of_var : t -> Expr.Var.t -> Value.t

(** Resolve local bindings by identity. Hoist other values as captures, including values
    from an enclosing transformation when interpreting the expression. *)
val intern_value : t -> Value.t -> Value.t Expr.Atom.t

val handle : t -> f:(unit -> 'a) -> 'a

(** Whether an operation here would be traced into a program. *)
val is_active : unit -> bool

(** Create once per invocation of a checkpointed function's linear map or pullback. When
    staging, [f]'s equations join [block] in the active trace. *)
val replayer : unit -> block:int -> f:(unit -> 'a) -> 'a

(** In a checkpointed forward pass, group a block's inputs if it contains a parameter
    gather that opted into replay. Keep any existing nested derivative barriers intact. *)
val with_gather_barrier : f:(unit -> 'a) -> 'a

val finish
  :  t
  -> parameters:Expr.Var.t list
  -> outputs:Value.t list
  -> out_tree_def:Value_tree.Def.t
  -> Value.t Expr.t

val flat_def : Value.t list -> Value_tree.Def.t

(** A temporary program records both which operations belong to the current pullback and
    which checkpoints the next derivative should re-establish. *)
type marks =
  { replays : int Expr.Var.Map.t
  ; checkpoints : Remat_scope.label Expr.Var.Map.t
  }

module Derivative : sig
  type t = (Value.t, Value.t list -> Value.t list) Expr.program * marks

  val trace
    :  evaluate:(t -> Value.t list -> Value.t list)
    -> primal:(Value.t Expr.t -> Value.t list -> Value.t list)
    -> shapes:Shape.t list
    -> f:(Value.t list -> Value.t list)
    -> t
end

val trace_scan : Control_flow.Scan.t -> Value.t Expr.t
val trace_cond : Control_flow.Cond.t -> on_true:Value.t Expr.t * on_false:Value.t Expr.t
