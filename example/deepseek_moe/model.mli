(** A DeepSeekMoE decoder with one dense layer followed by sparsely routed layers. *)

open! Core
open! Fox_core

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
    ; init_std : float
    }
  [@@deriving sexp_of]

  (** Dimensions of DeepSeekMoE 16B Base. Creating this model requires over 60 GiB for
      parameters alone. Use [tiny] for single-device experiments. *)
  val deepseek_moe_16b : t

  (** Three layers, preserving the two shared and six of 64 routed experts. *)
  val tiny : vocabulary:int -> t

  (** Include both untied embedding matrices in both counts. Only the selected routed
      experts contribute to [active]. This does not count padding or temporary buffers. *)
  val parameter_counts : t -> total:int * active:int
end

type t [@@deriving fox]

(** Initialize Float32 weights and unit RMSNorm gains. *)
val create : config:Config.t -> seed:int -> t

(** [block_size] controls the rows per routed matrix product. [bf16] rounds projection
    operands and products to Bfloat16. Router scores, residuals, attention, normalization
    and outputs stay Float32. [balance] sums the per-sequence auxiliary losses across
    sparse layers, before weighting. *)
val%fox forward
  :  config:(Config.t[@static])
  -> block_size:(int[@static])
  -> bf16:(bool[@static])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> logits:(Value.t[@shape [ batch; time; vocabulary ]]) * balance:(Value.t[@shape []])

(** Next-token cross-entropy plus 0.001 times the summed balance loss. *)
val%fox loss
  :  config:(Config.t[@static])
  -> block_size:(int[@static])
  -> bf16:(bool[@static])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape []])
