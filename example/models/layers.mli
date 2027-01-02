(** Shared layers for the examples. *)

open! Core
open! Fox_core

(** Each seed identifies one trainable tensor with a fixed shape. *)
type params = seed:int -> int iarray -> Value.t

(** Deterministic parameters for the float64 reference checks. *)
val weight : params

(** Project the last dimension, adding a bias by default. *)
val%fox linear
  :  ?bias:(bool[@static])
  -> seed:(int[@static])
  -> width:(int[@static])
  -> (params[@static])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** Affine layer normalization over the last dimension. *)
val%fox norm
  :  params:(params[@static])
  -> seed:(int[@static])
  -> (Value.t[@shape prefix @ [ channels ]])
  -> (Value.t[@shape prefix @ [ channels ]])

(** Pre-normalized multi-head attention and a feed-forward network, both with residual
    connections. With [memory], also attend to the encoder output between self-attention
    and the feed-forward network. Inputs have shape [batch, time, width]. Only
    self-attention uses the optional causal mask. *)
val%fox block
  :  ?causal:(bool[@static])
  -> ?key_bias:(bool[@static])
  -> seed:(int[@static])
  -> heads:(int[@static])
  -> (params[@static])
  -> ?memory:(Value.t[@shape [ batch; source; memory_width ]])
  -> (Value.t[@shape [ batch; time; width ]])
  -> (Value.t[@shape [ batch; time; width ]])
[@@requires width mod heads = 0]
