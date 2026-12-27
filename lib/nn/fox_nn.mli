(** Neural network layers with explicit parameter tensors. All functions support eager
    execution, automatic differentiation and JIT tracing. *)

open! Core
open! Fox_core

(** Project the last axis using a matrix of shape [input_width, output_width] and
    optionally add a vector of length [output_width]. The projection shares one matrix
    across all leading axes. [precision] is forwarded to [Value.matmul]. *)
val linear
  :  ?precision:Matmul_precision.t
  -> ?bias:Value.t
  -> weight:Value.t
  -> Value.t
  -> Value.t

(** Look up rows of a [vocabulary, width] matrix with an Int64 tensor of any rank.
    Repeated rows accumulate their gradients. *)
val embedding : weight:Value.t -> Value.t -> Value.t

(** Normalize each row over the last axis, using population variance and [eps] (default
    1e-5) inside the square root. Optional gain and bias are vectors matching the last
    axis. *)
val layer_norm : ?eps:float -> ?weight:Value.t -> ?bias:Value.t -> Value.t -> Value.t

(** Normalized attention weights before multiplying by the values. *)
val attention_weights
  :  ?precision:Matmul_precision.t
  -> ?causal:bool
  -> query:Value.t
  -> key:Value.t
  -> unit
  -> Value.t

(** Attention over the penultimate axis. The leading dimensions, including any head
    dimension, must match. Query and key have the same depth. Key and value have the same
    sequence length. With [causal=true], query [i] attends to keys [0..i]. [precision]
    applies to both matrix products. *)
val scaled_dot_product_attention
  :  ?precision:Matmul_precision.t
  -> ?causal:bool
  -> query:Value.t
  -> key:Value.t
  -> value:Value.t
  -> unit
  -> Value.t

(** Rectified linear unit with zero derivative at zero. *)
val relu : Value.t -> Value.t

(** GELU using the tanh approximation. *)
val gelu : Value.t -> Value.t

val silu : Value.t -> Value.t
