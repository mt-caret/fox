(** Score an uninterrupted token stream with overlapping validation windows. *)
open! Core

open! Ox
open! Fox_core

(** Each row of [windows] contains an even number of inputs followed by one target.
    Prepend half a row of preceding inputs to its first half. [previous] holds the
    preceding batch, including across replica boundaries. Keep the initial row as is. *)
val shift
  :  previous:int64 Tensor.Typed.t option
  -> int64 Tensor.Typed.t
  -> int64 Tensor.Typed.t

(** Combine per-half losses in two equally sized [batch, 2] arrays. The first row of the
    initial batch has no earlier context. Score all its targets in place. *)
val mean
  :  first:bool
  -> ordinary:float32 Tensor.Typed.t
  -> shifted:float32 Tensor.Typed.t
  -> float
