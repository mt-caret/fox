open! Core
open! Fox_core

type t [@@deriving fox]

val context : int
val width : int
val dropout : float
val create : vocabulary:int -> seed:int -> t

(** Map a batch of token IDs to logits with one entry per vocabulary item. Supply the
    embedding dropout mask only when training. [precision] applies to attention,
    feed-forward layers and the tied output projection. *)
val%fox forward
  :  ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> ?mask:(Value.t[@shape [ batch; 64; 384 ]])
  -> t
  -> (Value.t[@shape [ batch; 64 ]])
  -> (Value.t[@shape [ batch; 64; vocabulary ]])
