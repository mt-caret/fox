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

  (** Replace the MLPs at the listed zero-based [positions] with bias-free projections
      through [factor * width] hidden units. Positions are strictly increasing and
      [factor] is 1, 2 or 3. *)
  type compact =
    { positions : int iarray
    ; factor : int
    }
  [@@deriving sexp_of]

  type t =
    { width : int
    ; ngram_width : int option
    (** [Some d] projects the signed sum of [d]-wide rows to the residual width. With
        [None] the table already has residual width and there is no projection. *)
    ; depth : int
    ; vocabulary : int
    ; block_layout : [ `Sequential | `Mixed9 ]
    (** [`Mixed9] uses the original eleven-block positions for paired initialization and
        sparse injection. Compact and attention indices always count physical blocks. *)
    ; layers : int
    ; mlp_factor : int
    (** Ordinary MLP hidden width as a multiple of [width], from 1 to 4. *)
    ; compact : compact option
    ; value_embeddings : bool
    (** Add independent token embeddings to the attention values at source blocks 1, 2, 7
        and 9 in [mixed] or [mixed9]. One gather supplies all four slices. *)
    ; attention_layers : [ `All | `At of (int * [ `Wide | `Narrow ]) iarray ]
    ; narrow_window : int option
    (** Maximum number of visible keys including the current key in each narrow attention
        layer. Wide layers always use the full causal prefix. *)
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    ; copy_window : Copy_head.Window.t
    ; fp8_head : fp8
    ; fp8_qkv : fp8 (** Packed projection into queries, keys and values. *)
    ; fp8_project : fp8 (** Projection from attention channels back to model width. *)
    ; fp8_up : fp8 (** Expansion into the ordinary MLP hidden channels. *)
    ; fp8_down : fp8 (** Contraction after the squared ReLU. *)
    ; saturated_down_gradient : [ `Zero | `Straight_through ]
    (** The FP8 contraction stops the input gradient at saturation by default. *)
    }
  [@@deriving sexp_of]

  (** Twelve 768-wide layers with six heads each. Uses CUDA attention, Bfloat16 products
      and residuals, and the online sparse cross entropy. *)
  val reference : t

  (** Two 16-wide layers in Float32, suitable for CPU tests. *)
  val tiny : t

  (** An eleven-block decoder with attention in seven blocks. Layer numbers in
      [attention_layers] are zero-based, strictly increasing and nonempty. *)
  val seven : t -> t

  (** Halve the head depth for five of the seven attention sublayers. *)
  val mixed : t -> t

  (** Omit mixed blocks 6 and 8, retaining all attention and sparse injection sites. *)
  val mixed9 : t -> t

  val attention_count : t -> int
  val narrow_count : t -> int

  (** Number of ordinary MLPs. Only these use FP8 calibration. *)
  val ordinary_count : t -> int
end

(** Stack projections with common shapes for the optimizer. The attention bank holds
    interleaved Q, K and V, followed by all the output projections. Only layers with
    attention occupy slots in this bank. The optional compact bank stores expansions
    first, then output projections in the same orientation. *)
module Matrices : sig
  module Narrow : sig
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; channels; width ]]
      ; project : Value.t [@shape [ narrow_layers; width; channels ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; compact :
        (Value.t option
        [@fox.spec
          Fox.Spec.option
            (Fox.Spec.tensor [ Var "compact_matrices"; Var "hidden"; Var "width" ])])
    ; up : Value.t [@shape [ layers; expansion; width ]]
    ; down : Value.t [@shape [ layers; width; expansion ]]
    }
  [@@deriving fox]
end

(** Biases cover attention and ordinary MLPs. The head bias is indexed by vocabulary ID. *)
module Bias : sig
  module Narrow : sig
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; channels ]]
      ; project : Value.t [@shape [ narrow_layers; width ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; up : Value.t [@shape [ layers; expansion ]]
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
    ; token_values :
        (Value.t option
        [@fox.spec
          Fox.Spec.option (Fox.Spec.tensor [ Var "vocabulary"; Var "value_features" ])])
    ; ngram_projection :
        (Value.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Var "width"; Var "memory_width" ])])
    ; pointer :
        (Copy_head.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Copy_head))])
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
    enables a trainable, zero-initialized bias for each linear layer. With [copy_head] the
    final vocabulary slot is reserved for copying a visible input. *)
val create : config:Config.t -> seed:int -> bias:bool -> copy_head:bool -> t

(** Hidden states after the final RMS normalization. [ids] contains Int64 token IDs.
    [memory] is the signed sum of the two n-gram lookups, before any projection. *)
val%fox features
  :  config:(Config.t[@static])
  -> ?memory:(Value.t[@shape [ batch; time; memory_width ]])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; width ]])

(** Apply the output projection and smooth bound to the final hidden states. This lets the
    copy head reuse the same activations as the classifier. *)
val%fox classify
  :  config:(Config.t[@static])
  -> t
  -> (Value.t[@shape [ batch; time; width ]])
  -> (Value.t[@shape [ batch; time; vocabulary ]])

(** Bounded Float32 logits for next-token prediction. The last axis covers the entire
    vocabulary, including padding. With a copy head this includes its gate, before
    redistributing the gate's mass. *)
val%fox forward
  :  config:(Config.t[@static])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; vocabulary ]])

(** Mean cross entropy in nats across all positions. The targets are already shifted by
    one token. Bound the logits smoothly before normalization. With [classes], project
    only these rows of the classifier and its bias. [targets] then indexes [classes]. With
    [prediction], supervise the next three tokens using the supplied weights. With a copy
    head, reserve the final class for its gate and exclude that class from targets. The
    copy bonus applies only to the first prediction horizon. *)
val%fox loss
  :  config:(Config.t[@static])
  -> ?classes:(Value.t[@shape [ selected ]])
  -> ?prediction:(Value.t[@shape [ 3 ]])
  -> t
  -> inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape []])

(** Training with per-layer dequantization steps from the preceding update. [peaks]
    contains the largest squared ReLU value per ordinary MLP. Only [loss] has derivatives.
    Omitting [post_steps] keeps the usual FP8 or Bfloat16 projections and returns zeros
    for [peaks]. [first_order:true] lets the online loss share one sparse pullback between
    the observed token and the copy gate. This freezes the posterior split during
    differentiation, so use [first_order:false] for higher derivatives.

    Each row of [classes] selects a separate vocabulary for a contiguous, equally sized
    group of sequences. [targets] indexes the corresponding row. Supply [log_inverse] in
    the same order to correct for negative sampling. *)
val%fox loss_and_peaks
  :  config:(Config.t[@static])
  -> first_order:(bool[@static])
  -> ?memory:(Value.t[@shape [ batch; time; memory_width ]])
  -> ?post_steps:(Value.t[@shape [ layers ]])
  -> ?classes:(Value.t[@shape [ groups; selected ]])
  -> ?log_inverse:(Value.t[@shape [ groups; selected ]])
  -> ?prediction:(Value.t[@shape [ 3 ]])
  -> t
  -> inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> loss:(Value.t[@shape []]) * peaks:(Value.t[@shape [ layers ]])
