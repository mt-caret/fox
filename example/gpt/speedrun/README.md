# Training a decoder on FineWeb

Start with a small CPU run. It uses a repeating token stream and needs no data files.

```sh
dune exec example/gpt/speedrun/train.exe -- -tiny
```

For a short B300 experiment, run from the root of the checkout with the CUDA
adapter available. The dataset loader caches and verifies the first 100 million
training tokens and the validation shard. Use the release profile for timing.

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  dune exec --profile release example/gpt/speedrun/train.exe -- \
    -cuda -batch 16 -accumulation 4 -steps 1000 -shards 1 \
    -validation 80 -gap 200
```

For a longer experiment, omit those overrides. The default reads 18 training
shards and one validation shard (about 3.8 GB). A step uses 524,288 targets.
Every 250 steps and at the end, score the same first 10,485,760 validation
targets. The full schedule runs for 3,250 updates. Specify `-schedule-steps`
to measure a prefix without moving the end of the learning-rate decay.

The batch size counts 1,024-token sequences **per microbatch per device**.
`-devices 2` uses both visible GPUs in a single process. The default accumulation
and validation counts shrink with the number of devices to keep the global
batch and evaluation prefix fixed. Explicit counts override that adjustment.

For a closer comparison to the [optimization track](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/results/20260503_normuon/e0d0185f-ccb8-426d-8265-a4e762ec69f6.txt),
add `-shard-local -validation-f32`. With the first flag the loader takes 190
whole updates of 524,288 targets per file, then starts the next update at the
beginning of the next file. Normally Fox keeps the tail and continues into
the next file. The second flag computes the validation loss in Float32 without
rounding the bounded logits to Bfloat16. Both options leave the held-out
tokens, model and optimizer unchanged. Training still uses the online loss.

## What to compare

Use the same data, context, validation prefix and reduction when comparing
runs. Validation cross entropy is in nats per token. The training timer includes
the first compilation of the backward pass and optimizer. The elapsed timer also
includes initialization, data loading and evaluation. Cache the data before
comparing cold processes. Report the first evaluation below the chosen loss
and the time of that evaluation, alongside throughput after the first update.

## Model

The starting point is the [modded-nanoGPT optimization track](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/train_gpt_simple.py).
The decoder has 12 layers, width 768 and six heads. RMS normalization precedes
each sublayer and also normalizes queries and keys. Half the head dimensions
rotate. Feed-forward blocks square their ReLU outputs. A separate zero-initialized
head and a smooth bound of 15 precede cross entropy.

The default decoder omits biases. It keeps Float32 master weights and optimizer
state, accumulates **mean** gradients, and reads consecutive tokens across
shards. CUDA uses Bfloat16 activations and an online loss over Bfloat16
logits. By default, hidden matrices use five iterations of the Polar Express approximation
in Muon. Embeddings, classifier and normalization gains use AdamW. These
choices affect the learning curve. Compare against a rerun of this recipe
when measuring an optimization.

The CUDA configuration fuses the input, residual and final RMS normalizations.
Their reductions and gain gradients use Float32. One additional kernel normalizes
the projected queries and keys, applies split-half rotary embeddings, scales the
queries and packs them for attention. These operations use Float32 with a single
rounding to Bfloat16 at the end. The backward pass recomputes the two RMS values
per head from the projection. The value rows pass through unchanged in both
directions.

Keep the microbatch size and device count fixed when comparing learning curves.
Changing the reduction order can affect the last digits and eventually the
training trajectory.

## NorMuon

`-optimizer normuon` uses the decoder's five Polar Express iterations. It tracks
one second moment per row of a tall or square matrix and per column of a wide
matrix. Rescaling those rows or columns redistributes the update while preserving
the Frobenius norm of each matrix. At width 768 and depth 12 this adds 110,592
Float32 values (432 KiB) per replica.

`-optimizer normuon12` instead uses the twelve Newton–Schulz iterations of
[record 10 in modded-nanoGPT’s optimization track](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/results/20260503_normuon/e0d0185f-ccb8-426d-8265-a4e762ec69f6.txt#L163-L234).
Both versions use momentum 0.95, second-moment decay 0.95, peak learning rate
0.035 and weight decay 0.025 on hidden matrices. The default remains Muon.

`-record-rates` separately selects the record's AdamW settings for the remaining
parameters. Embeddings use 0.3, output weights use 0.003125 and normalization
gains use 0.01, all without weight decay.

For a smoke test on two virtual CPU replicas, run

```sh
dune exec example/gpt/speedrun/train.exe -- -tiny -devices 2 -optimizer normuon12 -record-rates
```

For numerical checks against eager PyTorch, set
`XLA_FLAGS=--xla_allow_excess_precision=false`. The default XLA configuration
can retain additional precision between Bfloat16 operations.

For the 3,300-step learning-rate horizon of the optimization track, measure
validation every 125 updates including step 3,250. With one CUDA device and
smaller microbatches, preserve the training and validation token counts with

```sh
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -batch 16 -accumulation 32 -validation 640 -gap 125 \
  -steps 3300 -optimizer normuon12 -record-rates -bias
```

To compare just the first 125 updates, add `-schedule-steps 3300` and change
`-steps` to `125`. Use the same validation prefix for both runs.

## Projection biases

`-bias` enables a trainable bias for the query, key, value and output
projections of attention, both feed-forward projections and the classifier.
All start at zero and follow the AdamW schedule of the normalization gains.
This adds 133,248 parameters at the full width. Compare with and without the
flag at fixed `-optimizer` and `-record-rates` settings.

## FP8 projections

`-fp8-head` selects the output classifier. `-fp8-mlp` selects both feed-forward
layers in each block. Each accepts `ste` or `full`, and omitting it keeps the
ordinary projection. For a paired 65,536-token run, compare this command with
a second run omitting the two FP8 options and `-fp8-dscale`.

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -shards 1 -batch 16 -accumulation 4 -context 1024 \
  -steps 1000 -schedule-steps 1000 -gap 200 -validation 80 -seed 1337 \
  -optimizer normuon12 -record-rates -bias \
  -fp8-head full -fp8-mlp full -fp8-dscale 64
```

Both modes train with E4M3FN-rounded operands. `ste` uses straight-through
derivatives with Bfloat16 cotangents. `full` also rounds the incoming
cotangent before computing the input and weight gradients. Bias gradients,
optimizer state and validation keep their usual precision. With `-tiny`,
enabling either option switches the example from Float32 to Bfloat16
products, including for validation. CUDA may lower these products to native
FP8 GEMMs. Compare validation loss and elapsed time as well as tokens/s.

The [ANVIL decoder](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/model/gpt.py)
inspired the projection choices. This experiment uses E4M3FN for both
directions, with fixed scales. Normalized inputs use 8, squared ReLU outputs
use 2 and weights use 512. To compensate for the loss mean and gradient
accumulation, multiply the per-token gradient scale by the number of tokens
per replica per update. The classifier uses 256 per token. Feed-forward
projections use `-fp8-dscale` (default 64). Large values can saturate at
448 and small values can round to zero before rescaling.

Both FP8 MLP modes stop the input derivative when a squared ReLU exceeds
224, the largest value the contraction can represent at its fixed scale.
For example, a ReLU output of 100 contributes 224 to the projection after
squaring and rounding. The earlier straight-through rule still multiplied
its incoming gradient by 200. This could send validation loss sharply
upward after several hundred apparently healthy FineWeb updates.

For a comparison with that earlier behavior, use the following command.
Omit `-fp8-unbounded-down` for the default rule. Both runs use the same
forward rounding, classifier and optimizer.

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -shards 1 -batch 8 -accumulation 8 -context 1024 \
  -steps 500 -schedule-steps 3300 -gap 25 -validation 8 -seed 1337 \
  -optimizer normuon12 -record-rates -bias \
  -fp8-head full -fp8-mlp full -fp8-unbounded-down
```

### Finish training in Bfloat16

To try higher precision near the end of training, add `-fp8-updates N` to
a run with FP8 projections. Updates 1 through N use the requested modes.
The remaining updates use Bfloat16 projections. The model, optimizer
moments, token position and learning-rate schedule continue across the
switch. The first Bfloat16 update includes compilation of its accumulation
graph, so include that cost when comparing time to a target loss.

For example, `-fp8-updates 800` on the 1,000-update command above keeps
the last 200 updates in Bfloat16. Use `-fp8-updates 0` for a Bfloat16
control or omit the flag to keep the selected projections throughout.
Validation always uses Bfloat16 projections in these comparisons.

### Calibrate squared ReLU between updates

The fixed contraction scale clips squared ReLU values above 224. With
`-fp8-lagged`, each MLP instead uses the peak from the previous optimizer
update, following the
[ANVIL MLP](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/model/gpt.py#L115).
Each replica measures its own maximum over all local microbatches. It starts
with a dequantization step of one. For a positive finite peak the next step
is `max(1e-6, min(peak, 1e12) * 1.03 / 448)`. Otherwise it keeps its current
step. No host read or cross-device reduction is required.

This mode uses a straight-through derivative even if a sudden increase
exceeds the 3% headroom. Calibration carries no gradient. It requires
`-fp8-mlp` and replaces the fixed-scale rule, so leave out
`-fp8-unbounded-down`. To compare with the bounded rule, run the same
command twice, once without `-fp8-lagged`.

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -shards 1 -batch 8 -accumulation 8 -context 1024 \
  -steps 500 -schedule-steps 3300 -gap 25 -validation 8 -seed 1337 \
  -optimizer normuon12 -record-rates -bias -validation-f32 -shard-local \
  -fp8-head full -fp8-mlp full -fp8-lagged
```
