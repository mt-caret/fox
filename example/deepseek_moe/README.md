# DeepSeekMoE in Fox

This example implements the decoder in [DeepSeekMoE 16B Base](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base).
It trains from scratch. The small preset keeps the routing pattern while
reducing the number of layers, sequence length and matrix sizes.

Start with the [offline CPU task](#train) or [exercise all 28 layers](#exercise-all-28-layers)
on one large GPU. For a learning curve, use the
[held-out text run](#measure-held-out-loss).

## Train

From the repository root, run a seeded next-token task without downloading
data. Each row repeats a newly sampled four-token pattern. Validation
uses a fixed, independently sampled set. A CPU run reduced validation
cross-entropy from 3.48 to 0.38 nats in 600 steps.

```sh
opam exec -- dune exec example/deepseek_moe/train.exe -- -check
```

For text, use the same [Tiny Shakespeare data](../gpt/nanogpt/data) and
90/10 split as the nanoGPT trainer. The dataset library downloads the
text once. This command reduced validation cross-entropy from 4.19 to 1.64
nats on 16 fixed validation batches on one RTX 4090. Results can vary
with the device and compiler.

```sh
opam exec -- dune exec example/deepseek_moe/train.exe -- \
  -cuda -bf16 -shakespeare -steps 3000 -batch-size 32 -block-size 32 \
  -eval-interval 500 -eval-iters 16 -check
```

Replace `-block-size 32` with `-ragged` to try the unpadded CUDA kernels.
These require compute capability 8.0 or later. The default tiled path also
works on CPU.

With `-cuda -bf16`, add `-fused-attention` to use packed cuDNN attention.
The model still applies RoPE in Float32, then rounds the query, key and
value tensors to Bfloat16. The fused kernel avoids allocating a square
score matrix for each attention head. In a 3,000-step Tiny Shakespeare
run with `-ragged`, validation cross-entropy went from 4.19 to 1.645 nats
with fused attention and 1.635 with the default attention.

Each step computes the loss, gradients, global norm clipping at one and
AdamW update in one JIT call. Float32 parameters and moments stay on the
device and are donated to the next step. `-bf16` uses Bfloat16 projections
with Float32 routing scores, residuals and, by default, attention. The
tiny run uses a 0.003 peak learning rate with 2% linear warmup and drops at 80% and 90%
of the run. `-check` requires validation cross-entropy to improve.

`training_objective` includes the auxiliary term. `validation_ce` measures
only next-token cross-entropy. `mean_balance` averages the unweighted
balance loss over sparse layers. A uniform router gives one. Throughput
includes batch generation, transfer and reading the training loss. It
excludes evaluation and the first update, which compiles the training step.

## Dimensions

| | Tiny Shakespeare preset | [16B Base config](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/config.json) |
|---|---:|---:|
| Vocabulary | 65 | 102,400 |
| Context | 32 | 4,096 |
| Width | 64 | 2,048 |
| Attention heads | 4 | 16 |
| Dense layers + MoE layers | 1 + 2 | 1 + 27 |
| First feed-forward width | 352 | 10,944 |
| Expert width | 48 | 1,408 |
| Shared + routed experts per token | 2 + 6 of 64 | 2 + 6 of 64 |
| Total parameters | 1,350,208 | 16,375,728,128 |
| Active parameters per token | 281,152 | 2,828,650,496 |

The counts include the separate input embeddings and output projection.
`Model.Config.deepseek_moe_16b` gives the full dimensions. The Float32
parameters alone need 61 GiB.

## Compare training with dense layers

See the [matched runs on one RTX 4090](../../benchmarks/deepseek_moe)
for validation curves, time to the same loss and a script to repeat the sweep.

Replace each sparse layer's router and experts with one dense SwiGLU.
`-dense active` matches the parameter count used per token and
`-dense total` matches the full parameter count, including the router
in both budgets. Rounding hidden widths to multiples of 16 gives 279,104
and 1,348,160 parameters in the tiny models. The embeddings, first
layer, attention, optimizer, seed and validation batches stay the same.

`-dense wide` instead spends part of the total budget on attention.
It triples the model width and head count, keeps the head dimension and
depth fixed, and gives each SwiGLU the same hidden width. Initial weight
standard deviation scales by the inverse square root of the width ratio.

```sh
opam exec -- dune build example/deepseek_moe/train.exe
trainer=_build/default/example/deepseek_moe/train.exe
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
set -- -cuda -bf16 -fused-attention -shakespeare -steps 3000 -seed 42 \
  -batch-size 32 -eval-interval 100 -eval-iters 16 -check
"$trainer" "$@" -ragged
"$trainer" "$@" -dense active
"$trainer" "$@" -dense total
"$trainer" "$@" -dense wide
```

For each run, find the first evaluation whose `validation_ce` reaches
the same target, measured in nats per character. `wall_s` includes
initialization, compilation and evaluation. Cache the dataset before
comparing wall time. `training_s` counts just the updates, and `steady_s`
also excludes the first update. Divide seconds by 3,600 for GPU-hours
on one device. The same-total comparison makes the feed-forward layers
unusually wide to isolate the effect of routing at fixed model width and
depth. Changing the width or depth could give a faster dense model.

Use `-size medium` to repeat the comparison with larger matrix products.
This keeps three layers and the same expert counts, scales the hidden
width to 512 and each expert to 352 units, and uses 128 characters per
sequence. Each attention head has 128 features, as in the full model.
There are 78,852,608 parameters, with 16,134,656 active per token. The
peak learning rate defaults to 0.0006 for all four medium models.
These commands train on 3,072,000 characters, the same count as above.

```sh
set -- -size medium -cuda -bf16 -fused-attention -shakespeare -steps 1000 \
  -seed 42 -batch-size 24 -eval-interval 50 -eval-iters 16 -check
"$trainer" "$@" -ragged
"$trainer" "$@" -dense active
"$trainer" "$@" -dense total
"$trainer" "$@" -dense wide
```

Compare within one size. Changing the sequence length changes both
the prediction task and the validation windows.

## Exercise all 28 layers

`full.exe` runs a short descent check at the original widths with a fixed
batch of real text. Follow the [CUDA setup](../../README.md#device-values-and-cuda)
first. Use the adapter and CUDA plugin from the pinned ocaml-openxla
revision and set `OPENXLA_LIBRARY` and `OPENXLA_GPU_PLUGIN`. If the CUDA
libraries live outside the runtime search paths, prefix each training
command with `"$ox/tools/with-cuda" "$cuda_work" opam exec --`.

The optional [preparation script](data/prepare.py) uses `uv` to install
the pinned tokenizer library, then fetches and verifies
Tiny Shakespeare and the [original tokenizer](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/521d2bc4fb69a3f3ae565310fcc3b65f97af2580/tokenizer.json).
It writes 332,030 decimal token IDs, including the leading BOS token.
You can prepare the file on a different host and copy it to the GPU
machine. The binary reads one decimal token ID per line and runs offline.
Each invocation starts with random weights and releases them on exit.

```sh
uv run example/deepseek_moe/data/prepare.py /tmp/deepseek.ids
opam exec -- dune build example/deepseek_moe/full.exe
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
full=_build/default/example/deepseek_moe/full.exe
"$full" -tokens /tmp/deepseek.ids -layers 2 -time 128
```

The two-layer rehearsal keeps the full vocabulary, dense first layer
and one sparse layer. The following command uses **all 28 layers** and a
single 4,096-token sequence. Use a large CUDA device such as a B300. Allow
space for the 61 GiB weights, their gradients and compiler temporaries.
`-memory-fraction` controls the preallocated pool and defaults to 0.8.

```sh
"$full" -tokens /tmp/deepseek.ids -layers 28 -time 4096 -steps 3
```

The first fixed-batch runs used seed 42 and the default learning rate of
0.01. These objectives include the routing loss. Expect small differences
as compiler versions and routing kernels change.

| Device | Layers | Tokens | Objectives before steps 1, 2 and 3 | Live GiB after step 3 |
|---|---:|---:|---|---:|
| RTX 4090 | 2 | 128 | 11.56 → 11.30 → 11.05 | 4.07 |
| B300 | 28 | 4,096 | 11.63 → 11.39 → 11.17 | 61.12 |

The B300 run also disabled sharded autotuning and wrote HLO dumps.
Its first update took 62.4 seconds including compilation. The next two
took about 215 ms each. XLA planned **95.32 GiB** for the training
computation, including temporaries. A device that fits the live weights
alone can still run out of memory.

The initializer compiles one Gaussian sampler for each matrix shape,
then supplies a fresh scalar key for every parameter. Projections use
Bfloat16, with fused attention and unpadded expert kernels. Each sparse
layer is recomputed during backpropagation by default. On a device with
more free memory, add `-keep-activations` to reuse the saved intermediates
and skip the extra expert projections. As a middle ground, `-save-products`
retains matrix products and fused attention and replays the surrounding
operations, including routing and SwiGLU. In a 28-layer gradient trace
this reduces forward expert projections from 108 to 54. The backward
products that compute gradients are the same in both cases. The step
clips the global gradient norm to one and donates the Float32 weights to a plain SGD
update to avoid storing Adam moments.

`-cache-experts` keeps a Bfloat16 working copy of each sparse layer's
two routed weight tensors. The optimizer updates the Float32 weights
and refreshes the copies in the same compiled step. This lets XLA
combine the conversion with the parameter write and saves reading
those weights again on the next forward pass. Budget an extra 1.03 GiB
between steps per sparse layer (27.84 GiB for the full model). Peak
memory also depends on how many temporary casts and activations XLA
would otherwise keep. The flag works with all three memory strategies.

Each objective is measured **before** the corresponding update, on
the same batch each time. The last objective must beat the first.
This checks whether the full architecture trains on one batch. For
held-out quality, run an [epoch](#measure-held-out-loss). Neither
experiment reproduces DeepSeek's pretraining.
`update_s` includes compilation on the first step. Transfer and donation
counts are cumulative for the update function. `resident_gib` measures
live allocations between updates and excludes temporary workspaces.

## Compare with dense Transformers at the full token budget

The [matched training runs](../../benchmarks/deepseek_moe/full.md) compare
time to the same held-out loss and include the complete validation curves.

`full.exe` accepts the same `-dense` controls as the character trainer.
At 28 layers each run uses 4,096 tokens per window, the original 102,400
token vocabulary and the same split, seed, precision and SGD settings.
The active and total controls preserve the 2,048-wide attention and
the dense first layer. Each replaces all subsequent feed-forward paths
with a single dense SwiGLU. The wide control also triples attention
width and uses the same feed-forward width in every layer.

| Control | Model width | Later feed-forward width | Parameters |
|---|---:|---:|---:|
| `active` | 2,048 | 11,280 | 2,827,765,760 |
| `total` | 2,048 | 92,944 | 16,374,843,392 |
| `wide` | 6,144 | 21,104 | 16,378,189,824 |

Use these commands only on a large CUDA device. Keeping the same number
of active parameters is an approximate arithmetic match. The dense models
read and update every weight even when matching the total parameter budget.
Only the MoE accepts `-cache-experts`.

```sh
set -- -tokens /tmp/deepseek.ids -layers 28 -time 4096 -epoch -keep-activations
"$full" "$@" -cache-experts
"$full" "$@" -dense active
"$full" "$@" -dense total
"$full" "$@" -dense wide
```

For a smaller rehearsal, `-layers 2` works with `active` and `total`.
Use at least `-layers 4` with `wide`, since its vocabulary and attention
matrices alone exceed the two- and three-layer parameter budgets.

## Measure held-out loss

Use `-epoch` in place of `-steps` to train on consecutive windows and
measure generalization. Split the original token stream 90/10 before
making windows. Each window advances by the context length, so targets
never repeat and no example spans the split. Both splits discard an
incomplete final window. At 4,096 tokens per window this gives 72
training windows and 8 validation windows on Tiny Shakespeare.

```sh
"$full" -tokens /tmp/deepseek.ids -layers 2 -time 4096 -epoch
"$full" -tokens /tmp/deepseek.ids -layers 2 -time 4096 -epoch -keep-activations
"$full" -tokens /tmp/deepseek.ids -layers 2 -time 4096 -epoch -keep-activations -cache-experts
```

Use `-layers 28` on a large GPU for the full network. Each run evaluates
every validation window before training, every `-eval-interval` updates
(default 12) and at the end. `validation_ce` excludes the router loss and
is measured in nats per DeepSeek token. It uses a different tokenization
from the tiny character model, so their losses cannot be compared directly.

`-batch-size` sets the number of independent training windows per update.
The default is one. Larger batches spread the cost of reading and updating
the expert weights over more tokens, at the expense of activation memory.
Training drops the last batch if incomplete. Validation always scores
every complete window individually. The learning rate stays fixed unless
you change it explicitly.

These trials cover the same 294,912 training targets and evaluate after
every 49,152 targets. They double the learning rate when doubling the batch
size as an experiment. The resulting updates can differ because the model
uses gradient clipping and takes fewer steps.

```sh
set -- -tokens /tmp/deepseek.ids -layers 28 -time 4096 -epoch -keep-activations -cache-experts
"$full" "$@" -batch-size 1 -eval-interval 12 -learning-rate 0.01
"$full" "$@" -batch-size 2 -eval-interval 6 -learning-rate 0.02
"$full" "$@" -batch-size 4 -eval-interval 3 -learning-rate 0.04
```

`wall_s` includes loading IDs, device initialization, compilation, training
and validation. `training_s` covers only the updates, including the first
compilation and batch uploads. `steady_s` also excludes the first update.
For a time-to-loss comparison, use `wall_s` at the first validation pass
that reaches the same target for both runs. The [B300 epoch benchmark](../../benchmarks/deepseek_moe/b300.md)
shows how to compare runs on the 28-layer network.

## Architecture

Each residual block uses pre-RMSNorm, bias-free multi-head causal attention
with split-half rotary embeddings and a SwiGLU feed-forward network. Only
the first block uses a fully dense feed-forward network.

The remaining blocks follow the [reference implementation](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/modeling_deepseek.py).
Both shared experts run on every token. Their intermediate activations
are concatenated so their summed output needs only one down projection.
The router uses a softmax over all 64 experts and keeps the six highest
probabilities **without renormalizing**. Each token receives the sum of
the shared path and its six weighted routed outputs.

The training objective adds 0.001 times the auxiliary loss from each sparse
layer to mean next-token cross-entropy. For each sequence, multiply each
expert's mean router probability by its fraction of assignments, sum and
multiply by the number of experts. Average over the batch. This follows
the [per-sequence setting](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/configuration_deepseek.py)
and the balance coefficient in [section 5.1 of the paper](https://arxiv.org/pdf/2401.06066#page=15).
The reference configuration uses the paper's 0.006 initialization standard
deviation for matrices. The published
[checkpoint configuration](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/521d2bc4fb69a3f3ae565310fcc3b65f97af2580/config.json)
lists `initializer_range` as 0.02. The tiny preset uses 0.02. RMSNorm
gains start at one.

## Checking the implementation

Run `dune build @example/deepseek_moe/runtest`. With the optional Torch
bindings installed, the tests compare a small three-layer decoder against
a separate libtorch implementation that evaluates all experts. They check
logits, the balance term, the training loss and every parameter gradient.
The CPU suite also traces gradients of all 16,375,728,128 parameters using
shape descriptors, with one checkpoint per sparse layer.

## Measure one layer

To exercise all 64 expert matrices at their original width without
allocating the full model, run the following from the repository root.

```sh
opam exec -- dune build example/deepseek_moe/benchmark.exe
bench=_build/default/example/deepseek_moe/benchmark.exe
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
"$bench" -cuda -bf16 -reference -mode compare -iterations 3
"$bench" -cuda -bf16 -reference -mode layer -iterations 2
"$bench" -cuda -bf16 -reference -ragged -mode compare -iterations 4
"$bench" -cuda -bf16 -reference -ragged -mode layer -iterations 4
"$bench" -cuda -bf16 -reference -ragged -fused-attention -mode layer -iterations 4
```

`compare` runs just the router and routed experts. Both paths project
the same inputs, select the same six experts per token, and use the same
weights. The dense baseline evaluates all 64 and masks the unselected
outputs. The sparse path uses the model's actual dispatch. Try `-skewed`
to send every token to the same six experts. `layer` measures a complete
sparse decoder block with attention, residuals and the shared experts.
`-mode dense` and `-mode sparse` isolate one path per process.

Each benchmark differentiates the root mean square of the output plus
the auxiliary loss with respect to both inputs and parameters. The
comparison checks the objective and the gradient norm. Times are the
median of seven rounds of blocking calls, after warmup, in milliseconds
per call. Inputs stay on device. Timing excludes initialization, compilation
and the checks on the loss and gradient norm. There is no optimizer step.

RTX 4090 runs with Bfloat16 projections and `-memory-fraction 0.60`
gave the following results. That flag preallocates a 14.1 GiB pool on
this card. XLA's planned memory includes arguments, outputs and temporaries
for the compiled forward and backward computation. The allocator and
compiler can use more.

| 4,096 tokens at width 2,048 | Forward | Forward + backward | XLA planned |
|---|---:|---:|---:|
| Routed experts, dense baseline | 36.55 ms | 104.71 ms | 10.33 GiB |
| Routed experts, tiled | 18.19 ms | 62.76 ms | 10.00 GiB |
| Routed experts, ragged | 10.47 ms | 25.82 ms | 4.98 GiB |
| Full block, tiled | 26.08 ms | 88.33 ms | 10.69 GiB |
| Full block, ragged | 18.37 ms | 51.76 ms | 6.54 GiB |
| Full block, ragged and fused attention | 13.23 ms | 35.65 ms | 5.47 GiB |

At the tiny preset's width of 64, also using 4,096 tokens, tiled products
with 64 rows per tile took 0.45 ms for forward and backward. Ragged
products took 0.69 ms and the dense baseline took 1.18 ms. The fastest
implementation depends on matrix sizes and routing.

To inspect the plan, add `--xla_dump_to=/tmp/fox-moe --xla_dump_hlo_as_text`
to `XLA_FLAGS` and inspect the GPU buffer assignments and memory usage reports.
The first compilation for each path computes the objective and gradients,
the second reduces the gradient norm and the third is forward only.

### Why block size matters

`Fox_nn.Moe.dispatch` pads each expert with up to `block_size - 1` empty
rows before a stable sort. This prevents a block from holding real rows
from different experts. Every assignment survives, including when one
expert is much more popular than the others.

At block size 128 the example performs 32,640 rows of expert work,
including padding, versus 262,144 dense rows. Larger blocks reduce the
number of weight copies but increase padding. The sparse path gathers
one copy of each projection matrix per block. The 255 blocks above need
4.11 GiB of Bfloat16 weight tiles. The larger per-block gradient occupies
5.48 GiB in Float32 before summing repeated expert contributions. XLA
can reuse storage across these phases. This cost can outweigh the saved
matrix products at small batch sizes and widths. Omit `-reference` and
vary `-batch-size` and `-block-size` to test the tradeoff on the tiny model.

### Unpadded CUDA projections

With `-ragged`, routing still sorts by expert, but all 24,576 selected
rows at the reference shape go straight into grouped matrix products.
Fox computes a histogram of the expert IDs. Each count gives the length
of one run of rows. When differentiating, a second grouped product with
transposed matrices gives the input gradients. A sum of outer products
within each run gives one weight gradient per expert, including a zero
matrix for an unused expert.

The experimental OpenXLA binding enables XLA's Triton ragged-dot fallback
for these computations so a weight gradient unsupported by cuDNN can
stay grouped. This is independent of the ordinary Triton GEMM flag above.
In an optimized HLO dump, look for `ragged-dot` in the cuDNN or Triton
fusions for all three products.
