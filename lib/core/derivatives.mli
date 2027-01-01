open! Core

(** Apply a custom derivative after checking for captured tracers and tangent linearity. *)
val custom_jvp
  :  primal:(Value_tree.t -> Value_tree.t)
  -> tangent:
       (input:Value_tree.t -> primal:Value_tree.t -> tangent:Value_tree.t -> Value_tree.t)
  -> Value_tree.t
  -> Value_tree.t
