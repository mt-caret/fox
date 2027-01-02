open! Core

(** Apply a custom derivative after checking for captured tracers and tangent linearity. *)
val custom_jvp
  :  primal:(Value_tree.t -> Value_tree.t)
  -> tangent:
       (input:Value_tree.t -> primal:Value_tree.t -> tangent:Value_tree.t -> Value_tree.t)
  -> Value_tree.t
  -> Value_tree.t

(** A custom pullback may be nonlinear in the cotangents. It is only evaluated by a
    reverse derivative and never transposed as a forward tangent program. *)
val custom_vjp
  :  primal:(Value_tree.t -> Value_tree.t)
  -> forward:(Value_tree.t -> value:Value_tree.t * residuals:Value_tree.t)
  -> backward:(residuals:Value_tree.t -> cotangents:Value_tree.t -> Value_tree.t)
  -> Value_tree.t
  -> Value_tree.t

val primitive_jvp
  : (operands:Value.t iarray
     -> primal:Value.t
     -> tangents:Value.t option iarray
     -> Value.t)
      Type_equal.Id.t

type pullback =
  { accumulate_into : int option
  ; apply :
      operands:Value.t iarray
      -> active:bool iarray
      -> cotangent:Value.t
      -> accumulated:Value.t option
      -> Value.t option iarray
  }

val primitive_vjp : pullback Type_equal.Id.t

val pushforward
  :  Primitive.t
  -> operands:Value.t iarray
  -> primal:Value.t
  -> tangents:Value.t option iarray
  -> transpose:bool
  -> Value.t

val pullback
  :  Primitive.t
  -> rule:pullback
  -> accumulated:Value.t option
  -> operands:Value.t iarray
  -> active:bool iarray
  -> cotangent:Value.t
  -> Value.t list
