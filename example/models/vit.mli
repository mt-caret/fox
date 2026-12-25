(** A miniature Vision Transformer for batches of 4×4 RGB images in channels-last order. A
    single two-head encoder block feeds a three-class classifier. *)

open! Core
open! Fox_core

val example : Value.t Model.t
