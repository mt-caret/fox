# Training libraries

Add the libraries you need to your Dune `libraries` field. Each works with
`Fox_core.Value` and can be used without Torch. Use `(pps ppx_jane fox.ppx)`
for the checked shape declarations in the example below.

| Library | API |
| --- | --- |
| [fox.nn](nn/fox_nn.mli) | Linear projections, embeddings, layer normalization, attention and activations |
| [fox.loss](loss/fox_loss.mli) | Dense and sparse classification, binary cross-entropy and squared error |
| [fox.random](random/fox_random.mli) | Splittable keys, Gaussian and Xavier initialization, dropout |
| [fox.optim](optim/fox_optim.mli) | SGD, Adam, AdamW, global gradient clipping and cosine decay |
| [fox.checkpoint](checkpoint/fox_checkpoint.mli) | Atomic snapshots of parameter and optimizer trees |

## Layers and losses as Fox functions

Layers, losses, dropout and optimizer updates expose their shape contracts
through `val%fox`. Pass a layer directly to `Fox.jit` or a scalar loss over
floating-point inputs to `Fox.grad`.
For example, `let project = Fox.jit (Fox_nn.linear ())` takes a layer with
the default precision and returns a function you can call as
`project ~weight ~bias x` or `project ~weight x`. To set a static option,
pass it before `()`. The weight, bias and input are dynamic tensors.

Use `[@fox]` when calling a layer inside another Fox function. Eager calls
and JIT tracing both check the layer's input and output shapes. Host-side
initializers, schedules and checkpoint operations are ordinary OCaml functions.

## A classifier with dropout

```ocaml
open! Core
open! Fox_core

let rate = 0.1
let key = Fox_random.key 42
let ~left:init_key, ~right:training_key = Fox_random.split key
let weight =
  Fox_random.xavier_normal ~type_:Float32 ~fan_in:128 ~fan_out:10 init_key
;;

let dropout_key ~step = Fox_random.fold_in training_key step |> Fox_random.device_key

let%fox objective
  ~(x : (Value.t[@shape [ batch; inputs ]]))
  ~(key : (Value.t[@shape []]))
  ~(labels : (Value.t[@shape [ batch ]]))
  (weight : (Value.t[@shape [ inputs; classes ]]))
  : (Value.t[@shape []])
  =
  let mask = (Fox_random.dropout_mask_from_key ~rate ~dims:(Value.dims x) [@fox]) key in
  (Fox_random.dropout ~rate [@fox]) ~mask x
  |> (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight
  |> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets:labels
;;
```

This takes float32 features of shape `[32; 128]` and Int64 labels of shape
`[32]`. Pass `~key:(dropout_key ~step)` each step. The compiled function
generates the mask from this scalar Int64 input. Reusing a key repeats
the mask. For multiple dropout sites inside a compiled function, use
`let ~left, ~right = (Fox_random.split_device_key [@fox]) key in` and
pass a different subkey to each site.

To sample on the host, call `Fox_random.dropout_mask` outside the JIT and
pass the mask in as an input. Skip dropout at inference time.

`Fox_nn.linear` treats every leading axis as part of the row count. For
example, it reshapes a `[8; 64; 384]` input into `[512; 384]`, multiplies it
by the shared weight matrix once and restores the batch and sequence axes.
Attention still uses separate products for each head. Both layers accept
the same optional precision request as `Value.matmul`.

## Training state

Define `module Opt = Fox_optim.Make (Params)` for a tree of floating-point
parameters of one precision. Call `Opt.init` once to pair the parameters
with zero moments. The state is a labelled tuple of `params`, `first_moment`
and `second_moment`. The two bias corrections carry the same moment labels.
Compile AdamW using
`let update = Fox.jit (Opt.adamw ~weight_decay:0.1 ())`. Pass the tensors
to `update ~learning_rate ~corrections ~gradients state`. Each
update returns a new state that can replace a donated input. The
[example runner](../example/run_training.ml) shows the full loop.

To resume, save the state with its completed step count and seed. On load,
pass a template tree as `~like` so the loader can validate field names,
shapes and types. Restored leaves are fresh host tensors. Reuse the same
model configuration, data order, optimizer settings and seed. For a
completed count of `n`, the next zero-based schedule and mask index is
`n`, and the next Adam correction step is `n + 1`.

## NVFP4 projections

`fox.quartet` adds a training projection that follows
[Quartet II in CloverLM](https://github.com/IST-DASLab/CloverLM/tree/806f17598423b8a34a692578b324a691cb5c8c94/quartet2).
Pass Bfloat16 activations `[tokens; input]`, Bfloat16 weights `[output; input]`
and a scalar Int64 key to `Fox_quartet.linear` inside `Fox.jit`. All three
extents must be positive multiples of 128. The result is Bfloat16.

For each group of 16 values the forward pass tries scaling the largest
magnitude to four or six and keeps the smaller squared error. It stores
values on the E2M1 grid with E4M3 block scales and one Float32 factor per
matrix. CUDA uses XLA's block-scaled product, which can select cuDNN on
Blackwell. CPU JIT uses a decoded Float32 product for checking small cases.

The pullback is a stochastic gradient estimator. For each gradient it
rotates both operands with the same randomized Hadamard matrix, rounds
again with the EDEN scale correction and stochastically rounds the block
scales. It supports first-order reverse mode. Use a new key for every
projection and training step. Replaying a checkpoint preserves the key.

For matrices that fit 32-bit indexing, the forward and EDEN kernels use
hardware FP4 conversion when every device reports CUDA compute capability
10.3. Other CUDA clients use explicit midpoint comparisons. Both paths
round ties to even and encode either sign of zero as zero when packing.

On CUDA, when both operands fit 32-bit indexing, the EDEN kernel writes
two E2M1 codes per byte, with the even column in the low nibble.
It emits a corrected Bfloat16 scale per 16 values. XLA normalizes and
stochastically rounds those scales using the projection key. Larger
operands use the XLA quantizer for both sides of the product.

Fox uses SplitMix64 for draws. The reference CUDA implementation
uses its own noise source, approximate
reciprocals and hand-tuned reductions. Expect different rounding decisions
and training trajectories. The [product tests](../test/quartet) compare
all three products with a scalar implementation using Fox's random stream.
