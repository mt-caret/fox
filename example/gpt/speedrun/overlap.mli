(** Score an uninterrupted token stream with overlapping validation windows. *)
open! Core

open! Ox
open! Fox_core

(** Each row of [windows] contains an even number of inputs followed by one target.
    Prepend half a row of preceding inputs to its first half. [previous] holds the
    preceding batch, including across replica boundaries. When it is absent, keep the
    first complete copy window unchanged, including the whole first group for a tail. *)
val shift
  :  window:Copy_head.Window.t
  -> previous:int64 Tensor.Typed.t option
  -> int64 Tensor.Typed.t
  -> int64 Tensor.Typed.t

(** Combine per-half losses in two equally sized [batch, 2] arrays. Keep the first
    [initial_rows] rows in full. This is one complete copy window at the start of the
    stream and zero rows for every later batch. *)
val mean
  :  initial_rows:int
  -> ordinary:float32 Tensor.Typed.t
  -> shifted:float32 Tensor.Typed.t
  -> float
