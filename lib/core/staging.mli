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

(** Create once per invocation of a checkpointed function's linear map or pullback. When
    staging, [f]'s equations join [block] in the active trace. *)
val replayer : unit -> block:int -> f:(unit -> 'a) -> 'a

(** In a checkpointed forward pass, group a block's inputs if it contains a parameter
    gather that opted into replay. Keep any existing nested derivative barriers intact. *)
val with_gather_barrier : f:(unit -> 'a) -> 'a

val replay_blocks : t -> int Expr.Var.Map.t

(** The recorded equations, in evaluation order. *)
val equations : t -> Value.t Expr.Eq.t list

(** The hoisted constants, as a map from each const-var to its value. *)
val consts_map : t -> Value.t Expr.Var.Map.t
