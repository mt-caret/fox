open! Core
open! Fox_core

type t =
  { summary : string
  ; input : Value.t
  ; forward : Value.t -> Value.t
  ; expected : Tensor.t
  }
