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
