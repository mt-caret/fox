(** A DeepSeekMoE decoder with one dense layer followed by sparsely routed layers. *)

open! Core
open! Fox_core

module Routing : sig
  type t =
    | Tiled of int
    | Ragged

  val of_flags : cuda:bool -> ragged:bool -> block_size:int option -> default:int -> t
  val block_size : t -> int
end

module Config : sig
  type t =
    { vocabulary : int
    ; context : int
    ; layers : int
    ; width : int
    ; heads : int
    ; dense_width : int
    ; expert_width : int
    ; shared_experts : int
    ; routed_experts : int
    ; experts_per_token : int
    ; dense_baseline : [ `Active | `Total | `Uniform ] option
    ; init_std : float
    ; fused_attention : bool
    ; checkpoint : [ `Recompute | `Save_products ] option
    }
  [@@deriving sexp_of]

  (** Dimensions of DeepSeekMoE 16B Base. Creating this model requires over 60 GiB for
      parameters alone. Use [tiny] for single-device experiments. *)
  val deepseek_moe_16b : t

  (** Three layers, preserving the two shared and six of 64 routed experts. *)
  val tiny : vocabulary:int -> t

  (** Three layers at a quarter of the reference width, preserving the 128 features per
      head and the exact expert-to-model width ratio. *)
  val medium : vocabulary:int -> t

  (** With [dense_baseline], replace each sparse layer's entire feed-forward path with one
      dense SwiGLU. [`Active] and [`Total] match the selected or all experts, including
      the router, rounded to the nearest 16 hidden units. [`Uniform] repeats the first
      layer's feed-forward width. *)
  val baseline_width : t -> int option

  (** Triple the width and number of heads, then match the parameter budget by giving all
      feed-forward layers the same hidden width. *)
  val wider : t -> t

  (** Include both untied embedding matrices in both counts. Only the selected routed
      experts contribute to [active]. This does not count padding or temporary buffers. *)
  val parameter_counts : t -> total:int * active:int
end

type t [@@deriving fox]

(** [prepare] takes a Float32 model. [working] provides the weights for forward and
    backward with [bf16:true]. [masters] returns the original Float32 model for the
    optimizer. With [cache_experts], also retain Bfloat16 copies of the two routed
    projections in every sparse layer. Call [prepare] after each update so the compiler
    can fuse the casts with the parameter writes. *)
module Training : sig
  type t [@@deriving fox]
end

val%fox prepare : cache_experts:(bool[@static]) -> t -> Training.t
val%fox working : Training.t -> t
val%fox masters : Training.t -> t

(** Initialize Float32 weights and unit RMSNorm gains. *)
val create : config:Config.t -> seed:int -> t

(** Initialize directly on [client], compiling one normal sampler per matrix shape. This
    uses [Fox_random.normal_from_key] and has the same distribution as [create] with
    different draws. The caller owns every leaf. *)
val create_on_device : client:Openxla.Client.t -> config:Config.t -> seed:int -> t

(** Split a batch of consecutive token IDs into inputs and next-token targets. *)
val%fox split
  :  time:(int[@static])
  -> (Value.t[@shape [ batch; time + 1 ]])
  -> ids:(Value.t[@shape [ batch; time ]]) * targets:(Value.t[@shape [ batch; time ]])

(** [Tiled n] packs [n] rows per routed matrix. [Ragged] uses unpadded, contiguous
    projections on CUDA. [bf16] rounds projection operands and products to Bfloat16.
    [config.fused_attention] also runs CUDA causal attention in Bfloat16 after Float32
    RoPE. [config.checkpoint] selects a [Fox.remat] policy for all layers after the first,
    with [None] retaining the activations used by the backward pass. Router scores,
    residuals, normalization and outputs stay Float32. [balance] sums the per-sequence
    auxiliary losses across sparse layers, before weighting. *)
val%fox forward
  :  config:(Config.t[@static])
  -> routing:(Routing.t[@static])
  -> bf16:(bool[@static])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> logits:(Value.t[@shape [ batch; time; vocabulary ]]) * balance:(Value.t[@shape []])

(** Next-token cross-entropy and unweighted mean balance per sparse layer. *)
val%fox evaluate
  :  config:(Config.t[@static])
  -> bf16:(bool[@static])
  -> routing:(Routing.t[@static])
  -> t
  -> (Value.t[@shape [ batch; columns ]])
  -> cross_entropy:(Value.t[@shape []]) * balance:(Value.t[@shape []])

(** Next-token cross-entropy plus 0.001 times the summed balance loss. *)
val%fox loss
  :  config:(Config.t[@static])
  -> routing:(Routing.t[@static])
  -> bf16:(bool[@static])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape []])

(** A Bfloat16 training step with Float32 SGD and gradient clipping at norm 1. Keep the
    same cache policy as the input state. *)
val%fox train_step
  :  config:(Config.t[@static])
  -> learning_rate:(float[@static])
  -> routing:(Routing.t[@static])
  -> Training.t
  -> (Value.t[@shape [ batch; columns ]])
  -> state:Training.t * loss:(Value.t[@shape []])

(** One routed feed-forward path, including the router projection, selection, expert
    projections, weighted sum and auxiliary loss. *)
val%fox routed
  :  k:(int[@static])
  -> routing:(Routing.t[@static])
  -> bf16:(bool[@static])
  -> router:(Value.t[@shape [ width; experts ]])
  -> down:(Value.t[@shape [ experts; middle; width ]])
  -> gate_up:(Value.t[@shape [ experts; width; 2 * middle ]])
  -> (Value.t[@shape [ batch; time; width ]])
  -> output:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])

(** A complete sparse decoder block, including attention and the shared path. *)
module Sparse : sig
  type t [@@deriving fox]

  val create : Config.t -> Fox_random.t -> t

  val%fox forward
    :  config:(Config.t[@static])
    -> routing:(Routing.t[@static])
    -> bf16:(bool[@static])
    -> positions:Fox_nn.Rotary.t
    -> t
    -> (Value.t[@shape [ batch; time; width ]])
    -> output:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])
end
