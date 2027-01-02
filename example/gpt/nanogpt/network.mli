(** Bias-free nanoGPT with trainable normalization gains and a tied language model head. *)

open! Core
open! Fox_core

module Config : sig
  type t =
    { context : int
    ; width : int
    ; heads : int
    ; layers : int
    ; vocabulary : int
    ; dropout : float
    ; fused_attention : bool
    ; fused_layer_norm : bool
    ; bf16_residual : bool
    ; tanh_gelu : bool
    ; online_loss : bool
    }
  [@@deriving sexp_of]
end

module Block : sig
  type t =
    { attention_gain : Value.t [@shape [ width ]]
    ; qkv : Value.t [@shape [ width; 3 * width ]]
    ; project : Value.t [@shape [ width; width ]]
    ; mlp_gain : Value.t [@shape [ width ]]
    ; expand : Value.t [@shape [ width; 4 * width ]]
    ; contract : Value.t [@shape [ 4 * width; width ]]
    }
  [@@deriving fox]
end

module Blocks : Treeable.S with type t = Block.t iarray

val blocks_spec : Blocks.t Fox.Spec.t

type t =
  { tokens : Value.t [@shape [ vocabulary; width ]]
  ; positions : Value.t [@shape [ context; width ]]
  ; blocks : (Blocks.t[@fox.spec blocks_spec])
  ; final_gain : Value.t [@shape [ width ]]
  }
[@@deriving fox]

(** Initialize Float32 parameters with scaled residual projections. *)
val create : config:Config.t -> seed:int -> t

(** [key] is a scalar Int64 dropout key. Supply a fresh one at each training step. Omit it
    for evaluation. [bf16] uses Bfloat16 matrix products while preserving Float32
    normalization, logits and parameter gradients. [bf16_residual] also stores and adds
    the activations between blocks in Bfloat16. By default they stay Float32.

    For gradients through a single token, set [config.fused_attention] to [false]. cuDNN
    requires at least two time steps for the attention pullback. *)
val%fox forward
  :  config:(Config.t[@static])
  -> bf16:(bool[@static])
  -> ?key:(Value.t[@shape []])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; vocabulary ]])

(** Project onto selected rows of the tied classifier. [candidate_ids] determines the
    order of the logits on the final axis. The input embeddings still use the complete
    vocabulary. *)
val%fox sampled_logits
  :  config:(Config.t[@static])
  -> bf16:(bool[@static])
  -> ?key:(Value.t[@shape []])
  -> candidate_ids:(Value.t[@shape [ classes ]])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; classes ]])
