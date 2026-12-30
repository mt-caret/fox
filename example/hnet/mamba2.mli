(** One residual Mamba-2 layer with expansion two, a causal depthwise convolution, one
    group of read/write vectors, and gated RMS normalization. *)

open! Core
open! Ox
open! Fox_core

type t [@@deriving fox]

val create
  :  width:int
  -> depth:int
  -> state:int
  -> residuals:int
  -> Splittable_random.t
  -> t

val%fox forward
  :  block:(int[@static])
  -> products:(Layers.products[@static])
  -> t
  -> (Value.t[@shape [ batch; time; width ]])
  -> (Value.t[@shape [ batch; time; width ]])
