(** Decoder inspired by the modded-nanoGPT optimization track. *)

open! Core
open! Ox
open! Fox_core

module Config : sig
  type t =
    { width : int
    ; depth : int
    ; vocabulary : int
    ; layers : int
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    ; ngram : Ngram.Config.t option
    }
  [@@deriving sexp_of]

  (** Twelve 768-wide layers with six heads each. Uses CUDA attention, Bfloat16 products
      and residuals, and the online sparse cross entropy. *)
  val reference : t

  (** Two 16-wide layers in Float32, suitable for CPU tests. *)
  val tiny : t
end

(** Stack projections with common shapes for the optimizer. The attention bank holds
    interleaved Q, K and V, followed by all the output projections. *)
module Matrices : sig
  type t =
    { attention : Value.t [@shape [ 4 * layers; width; width ]]
    ; up : Value.t [@shape [ layers; 4 * width; width ]]
    ; down : Value.t [@shape [ layers; width; 4 * width ]]
    }
  [@@deriving fox]
end

module Auxiliary : sig
  type t =
    { embedding : Value.t [@shape [ vocabulary; width ]]
    ; head : Value.t [@shape [ vocabulary; width ]]
    ; gains : Value.t [@shape [ norms; width ]]
    }
  [@@deriving fox]
end

type t =
  { matrices : Matrices.t
  ; auxiliary : Auxiliary.t
  ; memory :
      (Ngram.Table.t option
      [@fox.spec Fox.Spec.option (Fox.Spec.tree (module Ngram.Table))])
  }
[@@deriving fox]

(** Initialize the residual projections, untied output classifier and optional signed
    n-gram table to zero. *)
val create : config:Config.t -> seed:int -> t

(** Hidden states after the final RMS normalization. [ids] contains Int64 token IDs. When
    the memory is enabled, pass [hashes] from the corresponding [Ngram.Batch]. *)
val%fox features
  :  config:(Config.t[@static])
  -> ?hashes:Ngram.Hashes.t
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; width ]])

(** Bounded Float32 logits for next-token prediction. The last axis covers the entire
    vocabulary, including padding. *)
val%fox forward
  :  config:(Config.t[@static])
  -> ?hashes:Ngram.Hashes.t
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; vocabulary ]])

(** Mean cross entropy in nats across all positions. The targets are already shifted by
    one token. Bound the logits smoothly before normalization. *)
val%fox loss
  :  config:(Config.t[@static])
  -> ?hashes:Ngram.Hashes.t
  -> t
  -> inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape []])
