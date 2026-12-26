(** A small inference example with a fixed input and independently computed logits. *)

open! Core
open! Fox_core

type 'a t =
  { summary : string
  ; input : 'a
  ; forward : 'a -> Value.t
  ; expected : Tensor.t
  }
