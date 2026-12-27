open! Core
open! Fox_core
include Treeable.S

val fox_spec : t Fox.Spec.t
val context : int
val width : int
val dropout : float
val create : vocabulary:int -> seed:int -> t

(** Map a batch of token IDs to logits with one entry per vocabulary item. Supply the
    embedding dropout mask only when training. [precision] applies to attention,
    feed-forward layers and the tied output projection. *)
val forward : ?precision:Matmul_precision.t -> ?mask:Value.t -> t -> Value.t -> Value.t
