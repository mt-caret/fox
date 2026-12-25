(** Transformer layers for the small inference examples. *)

open! Core
open! Fox_core

(** Deterministic values in [-0.25, 0.25], independent of any global RNG. *)
val weight : seed:int -> int iarray -> Value.t

(** Project the last dimension, adding a bias by default. *)
val linear : ?bias:bool -> seed:int -> width:int -> Value.t -> Value.t

(** Affine layer normalization over the last dimension. *)
val norm : seed:int -> Value.t -> Value.t

(** Tanh approximation to GELU. *)
val gelu : Value.t -> Value.t

(** Pre-normalized multi-head attention and a feed-forward network, both with residual
    connections. With [memory], also attend to the encoder output between self-attention
    and the feed-forward network. Inputs have shape [batch, time, width]. Only
    self-attention uses the optional causal mask. *)
val block
  :  ?causal:bool
  -> ?memory:Value.t
  -> ?key_bias:bool
  -> seed:int
  -> heads:int
  -> Value.t
  -> Value.t
