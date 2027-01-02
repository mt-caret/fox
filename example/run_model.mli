(** Verify logits and input gradients across backends, or train on CPU or CUDA. *)

open! Core
open! Fox_core
open! Fox_models

val command : training:Run_training.t -> Value.t Model.t -> Command.t

(** Both tensors are runtime inputs. Only the floating-point [features] tensor is
    differentiated. *)
val indexed_command : training:Run_training.t -> Model.Indexed.t Model.t -> Command.t
