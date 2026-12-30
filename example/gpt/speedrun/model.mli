(** Decoder inspired by the modded-nanoGPT optimization track. *)

open! Core
open! Ox
open! Fox_core

module Config : sig
  (** Optional per-projection rounding. [scale] multiplies the incoming mean-loss
      cotangent, including the effect of local accumulation. *)
  type fp8 =
    | Disabled
    | Straight_through
    | Round_gradients of { scale : float }
  [@@deriving sexp_of]

  type t =
    { width : int
    ; depth : int
    ; vocabulary : int
    ; layers : int
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    ; fp8_head : fp8
    ; fp8_mlp : fp8
    ; saturated_down_gradient : [ `Zero | `Straight_through ]
    (** The FP8 contraction stops the input gradient at saturation by default. *)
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

(** Biases follow the same projection order as [Matrices]. The head bias is indexed by
    vocabulary ID. *)
module Bias : sig
  type t =
    { attention : Value.t [@shape [ 4 * layers; width ]]
    ; up : Value.t [@shape [ layers; 4 * width ]]
    ; down : Value.t [@shape [ layers; width ]]
    ; head : Value.t [@shape [ vocabulary ]]
    }
  [@@deriving fox]
end

module Auxiliary : sig
  type t =
    { embedding : Value.t [@shape [ vocabulary; width ]]
    ; head : Value.t [@shape [ vocabulary; width ]]
    ; gains : Value.t [@shape [ norms; width ]]
    ; bias : (Bias.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Bias))])
    }
  [@@deriving fox]
end

type t =
  { matrices : Matrices.t
  ; auxiliary : Auxiliary.t
  }
[@@deriving fox]

(** Initialize the residual projections and untied output classifier to zero. [bias]
    enables a trainable, zero-initialized bias for each linear layer. *)
val create : config:Config.t -> seed:int -> bias:bool -> t

(** Hidden states after the final RMS normalization. [ids] contains Int64 token IDs. *)
val%fox features
  :  config:(Config.t[@static])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; width ]])

(** Bounded Float32 logits for next-token prediction. The last axis covers the entire
    vocabulary, including padding. *)
val%fox forward
  :  config:(Config.t[@static])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; vocabulary ]])

(** Mean cross entropy in nats across all positions. The targets are already shifted by
    one token. Bound the logits smoothly before normalization. *)
val%fox loss
  :  config:(Config.t[@static])
  -> t
  -> inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape []])

(** Training with per-layer dequantization steps from the preceding update. [peaks]
    contains the largest squared ReLU value per layer. Only [loss] has derivatives.
    Omitting [post_steps] keeps the usual FP8 or Bfloat16 projections and returns zeros
    for [peaks]. *)
val%fox loss_and_peaks
  :  config:(Config.t[@static])
  -> ?post_steps:(Value.t[@shape [ layers ]])
  -> t
  -> inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> loss:(Value.t[@shape []]) * peaks:(Value.t[@shape [ layers ]])
