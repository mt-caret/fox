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

(** Split the input features and the rows of [weight] over [axis]. Sum the local products
    on that axis, then add the replicated bias once. The output is replicated along
    [axis]. To split the preceding projection by output columns, call [linear] with a
    local weight and bias and pass the result through a pointwise activation.

    [out_type] and [precision] apply to each local product. For Bfloat16 output, each
    replica rounds its local product to Bfloat16. [Fox.Parallel.Group.psum] widens these
    partials to Float32 for the sum and rounds back to Bfloat16. Use
    [~out_type:(T Float32)] with Bfloat16 inputs to keep both the partials and the sum in
    Float32. The bias must match the result type. Rounding can differ from a single dense
    projection.

    The pullback sums output cotangents over [axis]. With one loss per replica,
    differentiate before averaging the local gradients with
    [Fox_optim.Make.average_sharded_gradients]. *)
val%fox row_parallel_linear
  :  ?out_type:(Type.Packed.t[@static])
  -> ?precision:(Matmul_precision.t[@static])
  -> axis:(Mesh.Axis.t[@static])
  -> (unit[@static])
  -> ?bias:(Value.t[@shape [ outputs ]])
  -> weight:(Value.t[@shape [ local_inputs; outputs ]])
  -> (Value.t[@shape prefix @ [ local_inputs ]])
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

(** CUDA-only fused causal self-attention on packed BF16 queries, keys and values. The
    third axis selects Q, K and V in that order. Without a scalar Int64 [key] the
    operation evaluates without dropout. Supply a fresh key per layer and step during
    training. The cuDNN kernel determines the random stream, rounding and precision of the
    dropout rate. At a requested rate of [0.2], cuDNN 9.29 dropped about [51. /. 256.] of
    visible entries on a B300. Some kernels share mask decisions across query rows, as
    observed on Ada.

    The forward pass accepts a single time step. First-order reverse mode requires at
    least two time steps, with or without dropout. Use ordinary attention for single-step
    gradients, forward-mode differentiation, higher derivatives or other backends. *)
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

(** Reconstruct a parameter from its local shard. Gather once along each split dimension
    in tensor order and remove any end padding. The pullback reduce-scatters the
    contributions of all consumers into the original local shape.

    Set [~replay_in_remat:true] inside a checkpoint to trade an extra gather in the
    pullback for keeping only the local shard. All replicas must trace the same
    checkpoints, gathers and pullbacks. *)
val%fox gather_shards
  :  ?replay_in_remat:(bool[@static])
  -> layout:(Sharding.t[@static])
  -> (unit[@static])
  -> (Value.t[@fox.spec shard_spec layout])
  -> (Value.t[@fox.spec global_spec layout])

(** Explicit fixed-capacity dispatch and recombination over an expert mesh axis. *)
module Expert_parallel = Expert_parallel
