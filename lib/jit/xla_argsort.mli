open! Core

(** Sort each slice independently and return its permutation as Int64. *)
val run
  :  Openxla.Builder.t
  -> Openxla.Op.t
  -> dims:int iarray
  -> dim:int
  -> descending:bool
  -> Openxla.Op.t
