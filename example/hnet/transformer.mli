(** Pre-normalized Transformer block with partial rotary embeddings and a SwiGLU MLP. *)

open! Core
open! Ox
open! Fox_core

type t [@@deriving fox]

val create : width:int -> residuals:int -> Splittable_random.t -> t

val%fox forward
  :  heads:(int[@static])
  -> products:(Layers.products[@static])
  -> fused_attention:(bool[@static])
  -> rotary:Fox_nn.Rotary.t
  -> t
  -> (Value.t[@shape [ batch; time; width ]])
  -> (Value.t[@shape [ batch; time; width ]])
