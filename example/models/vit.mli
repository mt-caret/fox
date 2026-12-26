(** A miniature Vision Transformer with a single encoder block and a learned class token.
    Images use channels-last order. *)

open! Core
open! Fox_core

val example : Value.t Model.t

(** Classify noisy horizontal stripes, vertical stripes and checkerboards in 4×4 RGB
    images with 2×2 patches. *)
val training : Value.t Training.t

(** Train on MNIST with sixteen 7×7 patches per image. Validation uses the test split. *)
val dataset : unit -> Value.t Training.t
