(** Neural network layers with explicit parameter tensors. Unless otherwise noted,
    functions support eager execution, automatic differentiation and JIT tracing. Apply
    static options and [()] before passing a layer to a transformation, as in
    [Fox.jit (Fox_nn.linear ())]. *)

open! Core
open! Fox_core

(** Sparse routing, grouped expert projections and weighted recombination. *)
module Moe = Moe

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

(** A fixed FP8 scale and its reciprocal must both be positive, finite Float32 values. *)
val valid_fp8_scale : float -> bool

(** A Bfloat16 [linear] layer with E4M3FN-rounded operands. Each operand [x] is replaced
    by [round_e4m3fn (x * scale) / scale], using Float32 for scaling and rounding. Values
    beyond [448 / scale] in magnitude saturate. The bias is added in Bfloat16. [precision]
    defaults to [`Highest].

    Omit [input_scale] or [weight_scale] to compute that operand's scale on the device for
    each call. The largest absolute value maps to 448. The inverse scale is at least
    2⁻¹²⁰, so zero tensors stay zero. For a nonfinite maximum the scale is one. Passing
    both scales avoids both reductions.

    By default the straight-through estimator uses the identity derivative even at
    saturation. The input gradient uses the rounded weight and the weight gradient uses
    the rounded input. This differs from the zero derivative of [Value.round_e4m3fn]
    itself. Native FP8 acceleration depends on XLA, matrix dimensions and hardware.

    Set [saturated_input_gradient] to [`Zero] to stop the input derivative where
    [abs (x * input_scale) > 448]. This can prevent large activations from amplifying
    gradients after the forward projection has saturated. The derivative passes through at
    both endpoints and when small values round to zero. This option leaves the forward
    computation and weight derivative unchanged. It applies only to a fixed [input_scale].
    Automatic scaling already covers the observed input range.

    By default cotangents remain Bfloat16. Setting [gradient_scale] rounds the incoming
    cotangent before computing the input and weight gradients. Pass [gradient_format] only
    with [gradient_scale], the multiplier applied before rounding. The default gradient
    format is [`E4m3fn]. With [~gradient_format:`E5m2] it uses two fraction bits and
    saturates at [57344 / gradient_scale]. Each backward product then pairs an E5M2
    gradient with an E4M3FN operand. Both forward operands keep their original format. The
    bias gradient remains unrounded. Rounding is nonlinear, so this approximation supports
    first-order reverse mode only. Omit [gradient_scale] to use forward mode or higher
    derivatives. *)
val%fox fp8_linear
  :  ?input_scale:(float[@static])
  -> ?weight_scale:(float[@static])
  -> ?gradient_scale:(float[@static])
  -> ?gradient_format:([ `E4m3fn | `E5m2 ][@static])
  -> ?saturated_input_gradient:([ `Straight_through | `Zero ][@static])
  -> ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> ?bias:(Value.t[@shape [ outputs ]])
  -> weight:(Value.t[@shape [ inputs; outputs ]])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ outputs ]])

(** Apply a separate projection to each group of rows. The optional bias also has one
    vector per group. The scaling and derivative rules are those of [fp8_linear]. With no
    fixed scale, each operand uses a single scale across all groups. *)
val%fox fp8_batched_linear
  :  ?input_scale:(float[@static])
  -> ?weight_scale:(float[@static])
  -> ?gradient_scale:(float[@static])
  -> ?saturated_input_gradient:([ `Straight_through | `Zero ][@static])
  -> ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> ?bias:(Value.t[@shape [ groups; outputs ]])
  -> weight:(Value.t[@shape [ groups; inputs; outputs ]])
  -> (Value.t[@shape [ groups; rows; inputs ]])
  -> (Value.t[@shape [ groups; rows; outputs ]])

(** As [fp8_linear] with a runtime Float32 dequantization step. Each Bfloat16 input [x]
    becomes [round_e4m3fn (x / input_step) * input_step]. This uses straight-through input
    derivatives, including at saturation. The step carries no gradient. This lets a caller
    change the calibration between updates without recompiling the projection.

    Nonpositive or nonfinite steps use one. Finite positive steps are clamped to
    [2⁻¹²⁰, 2¹¹⁹] so both the reciprocal and the largest dequantized value fit in Float32.
    [weight_scale], [gradient_scale] and [gradient_format] have the same meaning and
    checks as in [fp8_linear]. *)
val%fox fp8_linear_step
  :  ?weight_scale:(float[@static])
  -> ?gradient_scale:(float[@static])
  -> ?gradient_format:([ `E4m3fn | `E5m2 ][@static])
  -> ?precision:(Matmul_precision.t[@static])
  -> (unit[@static])
  -> ?bias:(Value.t[@shape [ outputs ]])
  -> input_step:(Value.t[@shape []])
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

(** CUDA JIT only. Compute [rms_norm () ~weight (Value.cast x Float32)] with a Float32
    gain and round the result to Bfloat16. The default [eps] is 1e-6. Input formats,
    supported widths and derivative limits match [fused_layer_norm]. Reductions use a
    rounded reciprocal and may round differently. *)
val%fox fused_rms_norm
  :  ?eps:(float[@static])
  -> (unit[@static])
  -> weight:(Value.t[@shape [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])
  -> (Value.t[@shape prefix @ [ width ]])

(** Rotary position embeddings for attention queries and keys. *)
module Rotary = Rotary

(** Normalized attention weights before multiplying by the values. For Bfloat16 scores,
    compute the softmax in Float32 and round the probabilities back to Bfloat16. For
    causal self-attention [window] limits the number of visible keys as in
    [scaled_dot_product_attention]. *)
val%fox attention_weights
  :  ?precision:(Matmul_precision.t[@static])
  -> ?causal:(bool[@static])
  -> ?window:(int[@static])
  -> (unit[@static])
  -> query:(Value.t[@shape batch @ [ queries; depth ]])
  -> key:(Value.t[@shape batch @ [ keys; depth ]])
  -> (Value.t[@shape batch @ [ queries; keys ]])

(** Attention over the penultimate axis. The leading dimensions, including any head
    dimension, must match. Query and key have the same depth. Key and value have the same
    sequence length. With [causal=true], query [i] attends to keys [0..i]. [precision]
    applies to both matrix products.

    A positive [window] requires [causal=true] and equal sequence lengths. Query [i] sees
    keys [max 0 (i + 1 - window)] through [i]. The ordinary implementation still computes
    the dense scores. *)
val%fox scaled_dot_product_attention
  :  ?precision:(Matmul_precision.t[@static])
  -> ?causal:(bool[@static])
  -> ?window:(int[@static])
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

(** A fixed-capacity cache for one self-attention layer. All batch rows advance together.
    Thread the returned state through the decode loop. No state is kept on the compiled
    function. *)
module Kv_cache : sig
  type t [@@deriving fox]

  (** Create an empty host cache. Dimensions must be strictly positive. *)
  val empty
    :  type_:Type.Precision.t
    -> batch:int
    -> capacity:int
    -> kv_heads:int
    -> depth:int
    -> t

  (** Next write position as a scalar Int64. It is available inside a traced function
      without a host read. *)
  val%fox length : t -> (Value.t[@shape []])

  (** Return a cache containing the old prefix followed by [steps] new positions. Use the
      next write position to rotate the keys before appending them. Keep index checks
      enabled. An append past capacity raises. A position computed on device can require a
      synchronization on every JIT invocation. By default the old cache is still usable
      after a failed append. With explicit donation, a device-side failure consumes
      donated inputs. *)
  val%fox append
    :  t
    -> key:(Value.t[@shape [ batch; steps; kv_heads; depth ]])
    -> value:(Value.t[@shape [ batch; steps; kv_heads; depth ]])
    -> t
  [@@requires steps > 0 && steps <= capacity]

  (** Attend to all valid positions including the newest. Pass one query for that position
      per head, after any rotary embedding. A query against an empty cache yields zero. *)
  val%fox attend_last
    :  ?precision:(Matmul_precision.t[@static])
    -> (unit[@static])
    -> t
    -> query:(Value.t[@shape [ batch; 1; q_heads; depth ]])
    -> (Value.t[@shape [ batch; 1; q_heads; depth ]])
  [@@requires kv_heads > 0 && q_heads > 0 && q_heads mod kv_heads = 0]
end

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

(** Like [fused_causal_attention], with at most [window] visible keys including the
    current one. The same window applies to the forward pass and its pullback. A window at
    least as long as the input gives full causal attention. *)
val%fox fused_sliding_attention
  :  window:(int[@static])
  -> dropout:(float[@static])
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

(** E4M3FN calibration by contracting block. *)
module Block_fp8 = Block_fp8

(** Elementwise [silu gate * up]. Supply the two projections with the same shape and
    floating-point type. *)
val%fox swiglu
  :  gate:(Value.t[@shape dims])
  -> up:(Value.t[@shape dims])
  -> (Value.t[@shape dims])

(** Inspect traced attention and rotary calls by declaration identity. *)
module For_testing : sig
  val packed_attention
    :  Primitive.t
    -> (direction:[ `Forward | `Backward ] * window:int option) option

  val grouped_attention
    :  Primitive.t
    -> [ `Forward | `Backward of [ `Query | `Key | `Value ] ] option

  val packed_rotary : Primitive.t -> [ `Forward | `Tangent | `Backward ] option
end
