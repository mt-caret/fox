(** Commands that compare logits and input gradients across eager Fox, Torch and XLA. *)

open! Core
open! Fox_core
open! Fox_models

val command : Value.t Model.t -> Command.t

(** Both tensors are runtime inputs. Only the first, floating-point tensor is
    differentiated. *)
val indexed_command : (Value.t * Value.t) Model.t -> Command.t
