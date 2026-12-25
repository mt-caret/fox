(** A small inference example with a fixed input and independently computed logits. *)

open! Core
open! Fox_core

type t =
  { summary : string
  ; input : Value.t
  ; forward : Value.t -> Value.t
  ; expected : Tensor.t
  }
