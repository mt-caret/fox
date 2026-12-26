open! Core
open! Fox_core

type 'a t =
  { summary : string
  ; input : 'a
  ; forward : 'a -> Value.t
  ; expected : Tensor.t
  }
