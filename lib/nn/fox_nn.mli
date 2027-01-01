(** Neural network layers with explicit parameter tensors. Unless otherwise noted,
    functions support eager execution, automatic differentiation and JIT tracing. Apply
    static options and [()] before passing a layer to a transformation, as in
    [Fox.jit (Fox_nn.linear ())]. *)

open! Core
open! Fox_core

(** Project the last axis using a matrix of shape [input_width, output_width] and
    optionally add a vector of length [output_width]. The projection shares one matrix
    across all leading axes. [out_type] and [precision] are forwarded to [Value.matmul].
    The bias must match the result type. *)
val%fox linear
  :  ?out_type:(Type.Packed.t[@static])
  -> ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> ?bias:(Value.t[@shape [ outputs ]])
  -> weight:(Value.t[@shape [ inputs; outputs ]])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ outputs ]])

(** Look up rows of a [vocabulary, width] matrix with an Int64 tensor of any rank.
    Repeated rows accumulate their gradients. *)
val%fox embedding
  :  weight:(Value.t[@shape [ vocabulary; width ]])
  -> (Value.t[@shape prefix])
  -> (Value.t[@shape prefix @ [ width ]])

(** Normalize each row over the last axis, using population variance and [eps] (default
    1e-5) inside the square root. Optional gain and bias are vectors matching the last
    axis. Both means multiply the sum by a rounded reciprocal of the feature count. This
    can differ from [Value.mean] by rounding, especially for nearly constant rows. *)
val%fox layer_norm
  :  ?eps:(float[@static])
  -> (unit[@static])
  -> ?weight:(Value.t[@shape [ width ]])
  -> ?bias:(Value.t[@shape [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** Multiply each feature by [weight] after dividing each row by
    [sqrt (mean (x * x) + eps)]. The default [eps] is 1e-6. For Bfloat16, normalize in
    Float32 and round back before applying the gain. *)
val%fox rms_norm
  :  ?eps:(float[@static])
  -> (unit[@static])
  -> weight:(Value.t[@shape [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** CUDA JIT only. Normalize Float32 or Bfloat16 rows with a Float32 gain. This widens
    inputs to Float32 for [layer_norm () ~weight] and rounds the result to Bfloat16. Input
    gradients have the input type. Parallel reductions may round differently. Supports
    first derivatives, including gradients of the gain. The input must be nonempty, with
    32-bit element offsets and a width divisible by eight in [8, 1024]. *)
val%fox fused_layer_norm
  :  ?eps:(float[@static])
  -> (unit[@static])
  -> weight:(Value.t[@shape [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** Rotary position embeddings for attention queries and keys. *)
module Rotary = Rotary

(** Normalized attention weights before multiplying by the values. For Bfloat16 scores,
    compute the softmax in Float32 and round the probabilities back to Bfloat16. *)
val%fox attention_weights
  :  ?precision:(Matmul_precision.t[@static])
  -> ?causal:(bool[@static])
  -> (unit[@static])
  -> query:(Value.t[@shape batch @ [ queries; depth ]])
  -> key:(Value.t[@shape batch @ [ keys; depth ]])
  -> (Value.t[@shape batch @ [ queries; keys ]])

(** Attention over the penultimate axis. The leading dimensions, including any head
    dimension, must match. Query and key have the same depth. Key and value have the same
    sequence length. With [causal=true], query [i] attends to keys [0..i]. [precision]
    applies to both matrix products. *)
val%fox scaled_dot_product_attention
  :  ?precision:(Matmul_precision.t[@static])
  -> ?causal:(bool[@static])
  -> (unit[@static])
  -> query:(Value.t[@shape batch @ [ queries; depth ]])
  -> key:(Value.t[@shape batch @ [ keys; depth ]])
  -> value:(Value.t[@shape batch @ [ keys; width ]])
  -> (Value.t[@shape batch @ [ queries; width ]])

(** Portable grouped-query attention. Each batch row has one Boolean mask shared by all
    heads. A true entry allows a query to attend to that key. An all-false row returns
    zero for finite inputs. Supply the full mask, including any causal or window
    restrictions. The implementation computes dense scores.

    Contiguous query heads share keys and values. With four query heads and two key/value
    heads, queries 0 and 1 share head 0, queries 2 and 3 share head 1. Use one key/value
    head for multi-query attention. Both products use [precision]. *)
val%fox grouped_attention
  :  ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> mask:(Value.t[@shape [ batch; queries; keys ]])
  -> query:(Value.t[@shape [ batch; queries; q_heads; depth ]])
  -> key:(Value.t[@shape [ batch; keys; kv_heads; depth ]])
  -> value:(Value.t[@shape [ batch; keys; kv_heads; depth ]])
  -> (Value.t[@shape [ batch; queries; q_heads; depth ]])
[@@requires
  kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0 && depth > 0 && keys > 0]

(** Self-attention with grouped query heads. Position [i] attends to keys [0..i]. *)
val%fox grouped_causal_attention
  :  ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> query:(Value.t[@shape [ batch; time; q_heads; depth ]])
  -> key:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> value:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> (Value.t[@shape [ batch; time; q_heads; depth ]])
[@@requires
  kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0 && depth > 0 && time > 0]

(** Grouped causal attention within each document. Each true entry of the Boolean
    [document_starts] marks the first token of a fresh document. The first token in every
    batch row is implicitly a start. The mask covers attention only. Handle padding
    separately, reset any copy or n-gram history, and mask targets that would predict text
    in a later document. This implementation computes dense scores. *)
val%fox document_attention
  :  ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> document_starts:(Value.t[@shape [ batch; time ]])
  -> query:(Value.t[@shape [ batch; time; q_heads; depth ]])
  -> key:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> value:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> (Value.t[@shape [ batch; time; q_heads; depth ]])
[@@requires
  kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0 && depth > 0 && time > 0]

(** Fused causal self-attention over separate BF16 queries, keys and values in a CUDA JIT.
    A single key and value head implements multi-query attention. Set [window] to a
    positive number of positions including the current token to restrict the context.
    Differentiating the attention inputs requires [time >= 2]. A frozen block needs only
    the forward pass when linearizing or taking gradients of downstream parameters. Use
    [grouped_causal_attention] for higher derivatives or forward mode through the
    attention inputs. *)
val%fox fused_grouped_causal_attention
  :  ?window:(int[@static])
  -> (unit[@static])
  -> query:(Value.t[@shape [ batch; time; q_heads; depth ]])
  -> key:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> value:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> (Value.t[@shape [ batch; time; q_heads; depth ]])
[@@requires
  batch > 0
  && time > 0
  && kv_heads > 0
  && q_heads > 0
  && q_heads mod kv_heads = 0
  && depth > 0
  && depth <= 128
  && depth mod 8 = 0]

(** [fused_document_attention] shares the Boolean start mask convention of
    [document_attention]. It uses the same CUDA kernel family and has the same
    restrictions as [fused_grouped_causal_attention]. Packing requires [time >= 2] even in
    the forward pass. Each row starts a document implicitly. The capacity for the whole
    batch is [batch * slots_per_row]. A single row may use more slots if other rows use
    fewer. Choose a bound between two and [time]. Exceeding the capacity raises at run
    time, even with index checks disabled. Choosing [time] avoids this check.

    The pinned cuDNN frontend cannot run a deterministic backward pass for packed
    documents on SM8x and SM12x. Use [document_attention] in that case. *)
val%fox fused_document_attention
  :  ?window:(int[@static])
  -> slots_per_row:(int[@static])
  -> (unit[@static])
  -> document_starts:(Value.t[@shape [ batch; time ]])
  -> query:(Value.t[@shape [ batch; time; q_heads; depth ]])
  -> key:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> value:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  -> (Value.t[@shape [ batch; time; q_heads; depth ]])
[@@requires
  batch > 0
  && time >= 2
  && kv_heads > 0
  && q_heads > 0
  && q_heads mod kv_heads = 0
  && depth > 0
  && depth <= 128
  && depth mod 8 = 0]

(** CUDA-only fused causal self-attention on packed BF16 queries, keys and values. The
    third axis selects Q, K and V in that order. Without a scalar Int64 [key] the
    operation evaluates without dropout. Supply a fresh key per layer and step during
    training. The cuDNN kernel determines the random stream, rounding and precision of the
    dropout rate. At a requested rate of [0.2], cuDNN 9.29 dropped about [51. /. 256.] of
    visible entries on a B300. Some kernels share mask decisions across query rows, as
    observed on Ada.

    The forward pass accepts a single time step, including when linearizing or taking
    gradients of downstream parameters only. A gradient with respect to [qkv] requires at
    least two time steps, with or without dropout. Use ordinary attention for a single
    step gradient, forward mode or higher derivatives through [qkv], or other backends. *)
val%fox fused_causal_attention
  :  dropout:(float[@static])
  -> ?key:(Value.t[@shape []])
  -> (Value.t[@shape [ batch; time; 3; heads; depth ]])
  -> (Value.t[@shape [ batch; time; heads; depth ]])

(** Preserve NaNs and use a zero derivative at both zero and NaN. *)
val%fox relu : (Value.t[@shape dims]) -> (Value.t[@shape dims])

(** Use the tanh approximation by default. [~approximate:false] uses the erf formula from
    [Value.gelu]. *)
val%fox gelu
  :  ?approximate:(bool[@static])
  -> (unit[@static])
  -> (Value.t[@shape dims])
  -> (Value.t[@shape dims])

(** Evaluate the GELU approximation directly with [tanh]. This gives XLA the option of
    fusing it with a preceding matrix product on CUDA. The derivative uses the
    preactivation, widening Bfloat16 values to Float32 for the calculation. The derivative
    saturates to zero at negative infinity and one at positive infinity and propagates
    NaNs. [gelu ()] uses the equivalent sigmoid expression. The two can round differently,
    especially for large negative inputs. *)
val%fox gelu_tanh : (Value.t[@shape dims]) -> (Value.t[@shape dims])
val%fox silu : (Value.t[@shape dims]) -> (Value.t[@shape dims])
