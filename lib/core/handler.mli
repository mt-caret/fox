open! Core

(** Runs [f], evaluating each tensor op eagerly on the [Tensor] backend. *)
val eval : f:(unit -> 'a) -> 'a

(** Interpret control flow eagerly, using [handle] for each primitive. *)
val eval_with : f:(unit -> 'a) -> handle:(Value.t Op.t -> Value.t) -> 'a

(** [remat ~f x] runs [f x]. During [linearize] and reverse-mode differentiation,
    intermediate results inside [f] are recomputed from their inputs when needed by the
    linear map or pullback. Input tensors and closed-over values should stay unchanged.

    Only the innermost reverse pass drops these intermediate results. To save memory when
    differentiating a gradient, checkpoint the gradient function as well.

    Nested checkpoints share their outer block and policy. JIT compilation passes all
    inputs of a replayed block through one optimization barrier. This keeps the forward
    and replay computations distinct and makes the replay wait for the incoming
    cotangents. If every cotangent is constant or wrapped by another AD pass, the compiler
    can schedule replay earlier. A forward block containing an explicitly replayable
    parameter gather also waits for its inputs. Nested derivative barriers take
    precedence. *)
val remat : f:('a -> 'b) -> 'a -> 'b

(** [`Recompute] is equivalent to [remat]. It retains collectives and recomputes other
    operations on demand. [`Save_products] also retains dense and grouped matrix products,
    both forms of fused attention and primitives marked as [`Product]. The pullback can
    reconstruct cheaper intermediates without repeating those operations. *)
val remat_with_policy : policy:[ `Recompute | `Save_products ] -> f:('a -> 'b) -> 'a -> 'b

(** Forward-mode AD evaluates [f] at [primals] and its directional derivative along
    [tangents], returning both the primal and tangent outputs. Differentiated inputs and
    outputs must be floats. A function can close over boolean and integer tensors. *)
val jvp
  :  (module Treeable_intf.S with type t = 'in_)
  -> (module Treeable_intf.S with type t = 'out)
  -> f:('in_ -> 'out)
  -> primals:'in_
  -> tangents:'in_
  -> value:'out * tangent:'out

val jvp'
  :  f:(Value.t -> Value.t)
  -> primal:Value.t
  -> tangent:Value.t
  -> value:Value.t * tangent:Value.t

(** The derivative of a scalar [f] at [x] (its tangent for a unit input tangent). *)
val derivative : f:(Value.t -> Value.t) -> x:Value.t -> Value.t

val nth_order_derivative : n:int -> f:(Value.t -> Value.t) -> x:Value.t -> Value.t

(** Traces [f] with the dimensions and element types in [in_tree_def]. Captured constants
    are hoisted into [consts]. *)
val build_expr
  :  (module Treeable_intf.S with type t = 'in_)
  -> (module Treeable_intf.S with type t = 'out)
  -> f:('in_ -> 'out)
  -> in_tree_def:Value_tree.Def.t
  -> Value.t Expr.t

(** Trace a function of one float tensor. *)
val build_expr' : f:(Value.t -> Value.t) -> in_dims:int iarray -> Value.t Expr.t

(** Evaluates a traced [Expr.t] on the surrounding effect handler. *)
val eval_expr
  :  (module Treeable_intf.S with type t = 'in_)
  -> (module Treeable_intf.S with type t = 'out)
  -> Value.t Expr.t
  -> 'in_
  -> 'out

val eval_expr' : Value.t Expr.t -> Value.t -> Value.t

(** Linearizes [f] at [primals]: returns the primal output and the linear tangent map. *)
val linearize
  :  (module Treeable_intf.S with type t = 'in_)
  -> (module Treeable_intf.S with type t = 'out)
  -> f:('in_ -> 'out)
  -> primals:'in_
  -> 'out * ('in_ -> 'out)

val linearize'
  :  f:(Value.t -> Value.t)
  -> primals:Value.t
  -> Value.t * (Value.t -> Value.t)

(** Reverse-mode AD returns the primal output and a function mapping an output cotangent
    to the corresponding input cotangent. As with [jvp], only floats have tangents. *)
val vjp
  :  (module Treeable_intf.S with type t = 'in_)
  -> (module Treeable_intf.S with type t = 'out)
  -> f:('in_ -> 'out)
  -> primals:'in_
  -> 'out * ('out -> 'in_)

val vjp' : f:(Value.t -> Value.t) -> primal:Value.t -> Value.t * (Value.t -> Value.t)

(** [grad]ient of a scalar-valued [f], paired with its value. *)
val grad_and_value
  :  (module Treeable_intf.S with type t = 'in_)
  -> f:('in_ -> Value.t)
  -> x:'in_
  -> value:Value.t * gradient:'in_

val grad_and_value'
  :  f:(Value.t -> Value.t)
  -> x:Value.t
  -> value:Value.t * gradient:Value.t

val grad
  :  (module Treeable_intf.S with type t = 'in_)
  -> f:('in_ -> Value.t)
  -> x:'in_
  -> 'in_

val grad' : f:(Value.t -> Value.t) -> x:Value.t -> Value.t
