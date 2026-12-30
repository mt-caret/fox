(** Byte language models. One H-Net stage surrounds a causal Transformer with dynamic
    chunking and either Mamba-2 or Transformer outer layers. *)

open! Core
open! Ox
open! Fox_core

module Config : sig
  type architecture =
    | Hnet
    | Transformer_outer
    | Flat
  [@@deriving sexp_of]

  type t =
    { architecture : architecture
    ; outer_width : int
    ; outer_layers : int
    ; width : int
    ; layers : int
    ; heads : int
    ; state : int
    ; depth : int
    ; block : int
    ; target : float
    ; products : Layers.products
    ; fused_attention : bool
    }
  [@@deriving sexp_of]

  (** The released H-Net 1-stage Large architecture. Its unsharded Float32 parameters,
      gradients and Adam moments alone require over 10 GB. *)
  val large : t

  (** Smaller configurations with the same 2:3 outer-to-inner width ratio. *)
  val medium : t

  val small : t
  val tiny : t
end

module Outer : sig
  type t [@@deriving fox]
end

module Inner : sig
  type t [@@deriving fox]
end

type t =
  { outer : Outer.t
  ; inner : Inner.t
  }
[@@deriving fox]

(** Untied byte embeddings and language model head. *)
val create : config:Config.t -> seed:int -> t

(** Run the encoder and router to choose an exact bucket for this batch. Return the
    discrete decisions on device and a scalar maximum count per row. Pass the same
    [boundaries] back to [forward] with unchanged inputs and weights. *)
val%fox plan
  :  config:(Config.t[@static])
  -> Outer.t
  -> (Value.t[@shape [ batch; bytes ]])
  -> boundaries:(Value.t[@shape [ batch; bytes ]]) * required:(Value.t[@shape []])

(** Without a plan use [slots = bytes]. With a plan, [slots] may be reduced to any value
    between [required] and [bytes]. The encoder and routing probabilities remain
    differentiable. [fraction] counts retained bytes before padding. [Flat] bypasses
    routing and returns zero ratio loss. *)
val%fox forward
  :  config:(Config.t[@static])
  -> slots:(int[@static])
  -> ?boundaries:(Value.t[@shape [ batch; bytes ]])
  -> t
  -> (Value.t[@shape [ batch; bytes ]])
  -> logits:(Value.t[@shape [ batch; bytes; 256 ]])
     * ratio:(Value.t[@shape []])
     * fraction:(Value.t[@shape []])
