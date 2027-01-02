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

With `-cuda`, XLA preallocates 84% of each selected GPU by default.
On a shared GPU, set `-memory-fraction 0.35` to reserve 35% instead.
The fraction is relative to total memory on each device. Leave room for
other processes, CUDA libraries and driver allocations. The model,
optimizer and temporary arrays still have to fit in the smaller pool.
Moving the sparse table to host memory with `-ngram-host` can help.

For a closer comparison to the [optimization track](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/results/20260503_normuon/e0d0185f-ccb8-426d-8265-a4e762ec69f6.txt),
add `-shard-local -validation-f32`. With the first flag the loader takes 190
whole updates of 524,288 targets per file, then starts the next update at the
beginning of the next file. Normally Fox keeps the tail and continues into
the next file. The second flag computes the validation loss in Float32 without
rounding the bounded logits to Bfloat16. Both options leave the held-out
tokens, model and optimizer unchanged. Training still uses the online loss.

Without the copy head, Float32 validation uses the target logit as the
reference for each row.
The loss is `log(sum(exp(z - z_target)))`. Since the decoder bounds every
score between −15 and 15, even the largest exponential fits in Float32.
This saves a maximum reduction over the vocabulary. The summation order
can affect the last few digits of the loss.

## Validation context

Validation uses the training row length by default. Set `-validation-context T`
to score the same prefix with a different amount of history. Each replica
reads `batch × context / T` contiguous rows per validation microbatch, so
`T` must divide `batch × context` exactly. The loader reuses the last target
of each row as the first input of the next. Every target is scored once.

For example, `-batch 8 -context 2048 -validation-context 1024` trains on eight
long rows and scores sixteen shorter rows per device. Each path handles
16,384 targets per device and microbatch. Report both lengths when
comparing losses because shorter rows reset attention and n-gram history
more often.

## Validation cadence

Use `-late-validation` to keep the initial and final scores and run the
intermediate checks only in the last quarter of `-steps`. The first
eligible step is 75% of `-steps`, rounded up. The cadence still uses
multiples of `-gap`. With `-steps 10 -gap 4`, this scores steps 0, 8 and 10.
An explicit `-schedule-steps` sets the learning rate schedule independently.

Skipped checks save elapsed time. Training logs, prefetch boundaries and
sparse update waits stay on their usual schedule. Use the same validation
cadence when comparing time to a target loss. Fewer checks can miss an
earlier crossing.

## What to compare

Use the same data, context, validation prefix and reduction when comparing
runs. Validation cross entropy is in nats per token. The training timer includes
the first compilation of the backward pass and optimizer. The elapsed timer also
includes initialization, data loading and evaluation. Cache the data before
comparing cold processes. Report the first evaluation below the chosen loss
and the time of that evaluation, alongside throughput after the first update.

Add `-prefetch` to prepare one batch of host windows and sampled candidates
while the device accumulates gradients. The same host thread prepares each
update once, in order. It uses the upcoming batch size and sampling stage
and stops at every timing or validation boundary. Both timers include all
input preparation. The optimizer and the training loss still finish before
the next update starts.

## Model

The starting point is the [modded-nanoGPT optimization track](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/train_gpt_simple.py).
By default the decoder has 12 layers, width 768 and six heads. RMS
normalization precedes each sublayer and also normalizes queries and keys.
Half the head dimensions rotate. Feed-forward blocks square their ReLU
outputs. A separate zero-initialized head and a smooth bound of 15 precede
cross entropy.

The online loss applies this bound inside the CUDA kernel when it can
also compute the gradient in the same kernel. This avoids
writing separate bounded logits and slope tensors. The kernel can use a
different reduction order. The ordinary forward function still returns
Float32 bounded logits.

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

`-momentum` sets the gradient history decay for the hidden matrices with
either Muon or NorMuon. For example, `-momentum 0.9` gives each new gradient
a weight of 0.1 in the velocity, twice its weight at the default of 0.95.
The same coefficient sets the Nesterov lookahead. It leaves the second
moment in NorMuon and the AdamW parameters unchanged.

`-record-rates` separately selects the record's AdamW settings for the remaining
parameters. Embeddings use 0.3, output weights use 0.003125 and normalization
gains use 0.01, all without weight decay.

To tune the classifier alone, try `-longer-head-memory -head-rate 0.004`
with `-record-rates`. Each flag works independently. The first changes
the classifier's second-moment decay from 0.95 to its square root, doubling
the number of updates needed to halve an old contribution. The second
overrides its peak learning rate. The copy gate and sparse n-gram rows
keep their original rates and decay. The input table follows the classifier
while tied and uses its own optimizer after separation.

## Early multi-token prediction

Pass `-mtp-schedule-steps 1122` to train each position against the next
three tokens early in the run. They share one causal classifier and one
normalization. The [schedule](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/config.py#L54-L81)
starts with weights `1, 0.5, 0.25`. The third falls linearly to zero by
update 321, then the second reaches zero by update 682. Setting a different
horizon rescales both transitions independently of the learning rate.
Omit the flag for ordinary next-token training.

The [record's loss kernel](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/cross_entropy.py#L187-L223)
adds the weighted losses at each position. Fox averages this sum over the
original token count. The extra terms stop at a sequence edge or a new
document (FineWeb token 50256). A boundary token can itself be a target.
The three weights stay in the same input shape as they decay, so the
schedule needs no extra compilation.

Compare runs by time to **validation** loss. Training losses include the
extra terms. Validation always scores the immediate next token against
the full vocabulary. Throughput counts real input tokens once.

## Checks

For a smoke test on two virtual CPU replicas, run

```sh
dune exec example/gpt/speedrun/train.exe -- -tiny -devices 2 -optimizer normuon12 -record-rates
```

The pinned OpenXLA build preserves intermediate Bfloat16 rounding on CPU
and CUDA. Comparisons with eager PyTorch can still differ because the two
backends may accumulate products or reduce gradients in a different order.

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
layers in each block. Use `-fp8-qkv` for the packed query, key and value
projection, and `-fp8-attention-output` for the projection back to model width.
All accept `ste` or `full`. Omit a flag to keep that projection at its
ordinary precision.

To choose the two feed-forward precisions separately, replace `-fp8-mlp`
with `-fp8-mlp-up`, `-fp8-mlp-down` or both. For example, `-fp8-mlp-up full`
uses FP8 for the expansion and leaves the projection after the squared
ReLU in Bfloat16. This keeps the effect of large activations in that
projection while accelerating the first matrix product and its gradients.
The compact MLPs keep their existing precision.

For a paired 65,536-token run, compare this command with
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
enabling any of these options switches the example from Float32 to Bfloat16
products, including for validation. CUDA may lower these products to native
FP8 GEMMs. Compare validation loss and elapsed time as well as tokens/s.

The [ANVIL decoder](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/model/gpt.py)
inspired the projection choices. This experiment uses E4M3FN for both
directions, with fixed scales. The classifier and the first feed-forward
projection scale normalized inputs by 8. The packed attention projection
scales them by 56. Attention outputs use 16, squared ReLU outputs use 2
and weights use 512. To compensate for the loss mean and gradient
accumulation, multiply the per-token gradient scale by the number of tokens
per replica per update. The classifier uses 256 per token and both
attention projections use 448. Feed-forward projections use `-fp8-dscale`
(default 64). Large values can saturate at 448 and small values can round
to zero before rescaling.

Both FP8 MLP modes stop the input derivative when a squared ReLU exceeds
224, the largest value the contraction can represent at its fixed scale.
For example, a ReLU output of 100 contributes 224 to the projection after
squaring and rounding. The earlier straight-through rule still multiplied
its incoming gradient by 200. This could send validation loss sharply
upward after several hundred apparently healthy FineWeb updates.

In a [paired RTX 4090 run](../../../benchmarks/speedrun/saturation/README.md),
both rules gave similar losses through update 275. By update 300 the
straight-through run's validation loss had jumped from 4.8955 to 9.0318.
Stopping the gradient above 224 kept the loss falling, from 4.8727 to
4.8304. At update 500 the losses were 9.0094 and 4.5406, respectively.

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
an FP8 contraction (`-fp8-mlp` or `-fp8-mlp-down`) and replaces the fixed-scale rule, so leave out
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

## Sampling the classifier during training

At the start of a run, the vocabulary projection and the loss can take
longer than all the attention blocks together. To spend less time on them,
try a smaller classifier early and finish training with all the classes.

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  dune exec --profile release example/gpt/speedrun/train.exe -- \
    -cuda -batch 64 -accumulation 8 -validation 160 -gap 125 \
    -steps 3300 -optimizer normuon12 -record-rates -bias \
    -shard-local -validation-f32 -sampled-classes 16384 -sampled-updates 1980
```

The host includes every distinct target in each local microbatch, then
fills the remaining slots with other token IDs. A microbatch with too many
distinct targets raises before dispatch. The 3,300 updates above have at
most 14,015 distinct targets per microbatch. With 128 sequences the
maximum rises to 19,544. Changing the data order can change both numbers.

This changes the training objective. By default the selected logits use ordinary
cross entropy without a sampling correction. A smaller loss during this
phase is expected. Compare **full-vocabulary validation loss** at the
same elapsed time. Validation always scores every class. The training
timer includes sampling and compilation when the full classifier returns.

### Sampling small vocabularies with a large decoder batch

Use `-sample-groups 4` with `-batch 128` to draw a separate vocabulary for
each group of 32 consecutive sequences. Only the classifier splits. The
decoder still processes 128 sequences together. Each group includes all
its distinct targets, draws its own negatives and reserves its own copy
gate when requested. The number in `-sampled-stage` or `-sampled-classes`
applies to **each** group. The default is one group.

For example, compare these settings on the same stream.

| Batch | Accumulation | Groups | Sequences per classifier | Targets per update at context 1,024 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 16 | 1 | 32 | 524,288 |
| 128 | 4 | 4 | 32 | 524,288 |

Both draw the same vocabularies for a single replica with fixed data,
seed and sampling schedule. Rounding and accumulation order can change
gradients. Grouping can reduce the class count needed for a large batch,
at the cost of more rows of output weights and an extra gather. The head
uses one batched matrix multiplication. The full classifier and validation
stay unsplit.

### Estimating the partition

Pass `-sampling corrected` to draw negatives uniformly without replacement
and estimate the full partition. For a baseline using the same data, omit
`-sampling corrected`.

```sh
dune exec example/gpt/speedrun/train.exe -- -cuda -batch 16 -accumulation 2 \
  -architecture mixed -width 512 -bias -optimizer normuon12 -record-rates \
  -fp8-head full -fp8-mlp full -fp8-lagged -mtp-schedule-steps 1122 \
  -validation-f32 -validation 4 -steps 250 -schedule-steps 3300 -gap 25 \
  -shards 1 -shard-local -seed 1337 -sampled-classes 6144 \
  -sampled-updates 1122 -sampling corrected
```

The classifier always includes the P distinct targets. Of V total classes, the remaining
V − P are eligible for the C − P open slots. Each sampled negative
therefore represents (V − P) / (C − P) classes. Scale its contribution
to the partition by that factor. All target weights remain one.

The code adds the log weights **after** the smooth bound and uses a
Float32 softmax. Averaged over the possible draws, the partition estimate
equals the full partition. Taking its logarithm and differentiating can
still introduce bias. A proper subsample needs at least one negative slot.
Both policies can use the fused sparse CUDA loss. With correction, the
kernel adds a class offset to each bounded score before normalization.
Compare full validation loss at equal time, including the cost of
estimating the partition.

### Keeping frequent classes in the sample

The experimental `-sampling stratified` policy follows the
[exact and sampled bands in modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt/blob/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short/stratified_softmax.py#L1-L13).
Each replica counts only the first 1,048,576 training targets (32 with
`-tiny`). Until the next update, it uses the ordinary corrected sampler.
It then fixes the ranking by decreasing frequency, breaking ties by ID.
Every group still includes all observed labels and the optional copy gate.
It spends up to one third of the remaining slots on the highest-ranked
other observed IDs. These have unit weight. A uniform sample without
replacement estimates the remaining mass with the same correction as above,
counting all exact classes in P. Validation always uses the full vocabulary.

For a paired comparison at 16,384 training positions per microbatch,
keep `-batch 8 -context 2048 -sample-groups 2` fixed. Switch only
`-sampling corrected` to `-sampling stratified`. Size each candidate
set to leave room for a negative after including its distinct labels
and gate.

### Staging class counts

For several widths, replace `-sampled-classes` and `-sampled-updates` with
one `-sampled-stage STEP,CLASSES` per stage. For example, the same run can
start with 16,384 candidates, grow to 24,576 and finish with all classes.

```text
-sampled-stage 1,16384 -sampled-stage 1025,24576 -sampled-stage 1981,full
```

Start at update 1 and list stages in increasing order. Each start is
inclusive. The last stage continues to the end. For a short prefix,
keep `-schedule-steps 3300` and lower `-steps`. All stages are checked
against the full schedule, but only widths reached during training compile.
The same scan handles different class IDs at a given width.

[Track 1 in modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/sampled_softmax.py#L20-L25)
used the following widths, with steps converted to Fox's one-based updates.

| Updates | Classes |
|---|---:|
| 1–681 | 10,240 |
| 682–965 | 14,336 |
| 966–1,107 | 24,576 |
| 1,108 onward | Full |

Those counts fit the record's own microbatches. With 64 sequences of
1,024 tokens in the Fox example above, even the first microbatch has
10,913 distinct targets. Choose counts that cover the distinct targets
on **each replica** for the chosen batch size, context and data order.

## Change the batch during training

Use `-stage STEP,COUNT` to change the number of microbatches accumulated
per update starting at a one-based optimizer step. A third field sets a
multiplier on the current learning rate for that stage. It defaults to
one. Stages never reset the optimizer, its step counter or the decay
schedule. Each distinct count may compile a new gradient scan.

For example, on one GPU the following run starts at 131,072 tokens per
update, doubles the count at update 501 and doubles it again at 1,001.

```bash
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -batch 64 -accumulation 2 -stage 501,4 -stage 1001,8 \
  -steps 2000 -gap 125 -validation 160 -validation-f32 -shard-local \
  -optimizer normuon12 -record-rates -bias
```

This example uses 720,896,000 training targets. Each evaluation still
scores the same 10,485,760 validation targets. To stop after 600 updates
while preserving the same learning rates, use `-steps 600 -schedule-steps 2000`.
`-shard-local` skips a shard tail only when the next whole update would
reach or exceed the file length including its one lookahead token. Without
it, consecutive microbatches continue across files.

The [nanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/config.py)
also varies sequence lengths and attention windows. Here those remain
fixed so the batch schedule can be studied independently. Compare
cumulative training tokens and elapsed time to the same validation loss.

## Varying decoder depth

Use `-architecture dense11` to drop one of twelve blocks. Then use
`-architecture seven` to keep all eleven feed-forward sublayers and place
attention only before sublayers 0, 1, 2, 3, 5, 7 and 9. This is the
[ANVIL2 depth schedule](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2026-08-30_ANVIL2/README.md#L286-L294)
after renumbering the remaining blocks from zero. At the default width
each attention sublayer keeps six 128-dimensional heads, the same rotary
angles and the same score scale as the default decoder. Only active
projections, biases and gains occupy parameter and optimizer slots.

Compare the three architectures with a common seed, optimizer, schedule,
tokens per update and validation prefix. Check validation loss at equal
elapsed time as well as equal training tokens.

`-architecture mixed` keeps full 128-dimensional heads in blocks 3 and 9.
Blocks 0, 1, 2, 5 and 7 use 64-dimensional heads, full rotary coverage
and a score scale of 0.13. The default residual width remains 768.
This tests a variant of ANVIL2 within the packed cuDNN interface,
where Q, K and V share a head dimension. ANVIL2 retains 128-dimensional
values in blocks 0, 2 and 5. Fox stores each geometry in its own bank and
keeps the output projections in their optimizer orientation.

Add `-narrow-window 256` to `-architecture mixed` to keep at most 256 keys
in those five narrow layers. Each query at position i can see keys from
max(0, i − 255) through i. Blocks 3 and 9 and the optional copy head keep
the full causal prefix. This follows the
[short and long layer schedule](https://github.com/KellerJordan/modded-nanogpt/blob/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short/model/gpt.py#L37-L50)
in modded-nanoGPT. Training and validation use the same mask, including
in the CPU implementation. Omitting the flag keeps full causal attention
in every layer.

### Nine feed-forward blocks

`-architecture mixed9` removes blocks 6 and 8 from `mixed`. Both have only
a feed-forward sublayer and neither receives a sparse embedding. All seven
attention sublayers and all six optional sparse inputs remain in order.

| Role | Original `mixed` indices | Physical `mixed9` indices |
|---|---|---|
| Retained blocks | 0 1 2 3 4 5 7 9 10 | 0 1 2 3 4 5 6 7 8 |
| Narrow attention | 0 1 2 5 7 | 0 1 2 5 6 |
| Full-width attention | 3 9 | 3 7 |
| Sparse input | 0 1 4 5 9 10 | 0 1 4 5 7 8 |

The same seed initializes retained projections from their original positions.
Training allocates weights and optimizer slots only for retained blocks.
Use **physical** zero-based indices with `-compact-mlp`. For example, these
five compact layers use 1,024 hidden units at width 512. The other four
use 2,048. `-narrow-window` still applies only to narrow attention.

```sh
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -architecture mixed9 -width 512 -narrow-window 256 \
  -compact-factor 2 -compact-mlp 1 -compact-mlp 3 -compact-mlp 5 \
  -compact-mlp 6 -compact-mlp 7 -optimizer normuon12 -record-rates -bias \
  -batch 16 -accumulation 2 -steps 400 -shards 1 \
  -validation 4 -gap 25 -validation-f32
```

### Token embeddings for attention values

Use `-value-embeddings` with `-architecture mixed` or `-architecture mixed9`
to add a learned vector for each input token to four attention value
projections. Queries and keys keep their usual projections. The three
narrow sites use half the model width each and the final wide site
uses a full width. The sites are blocks 1, 2, 7 and 9 in `mixed`
and 1, 2, 6 and 7 in `mixed9`, counting from zero.

One embedding lookup supplies all four vectors. The table is separate
from both the input embeddings and the classifier, including during
weight tying. Its Adam learning rate stays at a third of the nominal
untied input embedding rate throughout training. At width 512 with
50,304 tokens this adds 64,389,120 Float32 weights
and two moment arrays, about 737 MiB in total before gradients and
temporaries. Leave the flag off to avoid that cost.

## Reusing earlier tokens

Add `-copy-head` to give the decoder two ways to predict the next token.
It can generate the token directly or copy it from the visible part of
the current row by default. The idea comes from the
[copy language model experiment](https://github.com/KellerJordan/modded-nanogpt/pull/379).
This version uses one attention head with the same head width as the
decoder. It uses the existing softmax for the gate and has no additional
sink. The pointer never crosses the GPT-2 document boundary token, 50,256.

With `-copy-head -copy-rows 2`, only the pointer can look back into
the previous row of each pair. Keep an even number of validation rows
per device. The sequential loader places adjacent rows on each replica
with one shared token at each prediction boundary.
Every local sampling group must contain an even number of rows. Copying
never crosses a pair, a replica or a microbatch. The document mask still
applies inside each pair. A pair of 1,024-token rows therefore gives the
pointer up to 2,048 inputs. The transformer, n-gram history and prediction
horizons still reset every 1,024 tokens. The row count, training targets,
sampled vocabulary and parameter shapes stay the same. Doubling the
pointer window doubles the number of pairwise scores it computes.

For a shorter overlap at **every** row boundary within a sampling
group, use `-copy-head -copy-tail 512`. This gives each query in a
2,048-token row 2,560 possible key positions before masking, 25%
more than the default. The copy head reuses the preceding row's
last 512 projected keys, so gradients through those keys flow back
to the original row. It never copies targets or looks ahead. The
first row of each group has no previous keys, including during
full-vocabulary validation. Document boundaries still reset copying.

The tail length must be positive and fit within both training and
validation rows. Each local batch must divide evenly into the requested
number of sampling groups with at least two rows each, even when
`-validation-context` changes the batch size. Choose either `-copy-tail`
or `-copy-rows 2`.

For example, an identifier may appear several times before the model
has to predict it again. The pointer adds the attention probabilities of
all matching occurrences, including the current input. Call this sum
`C(y)` for token `y`. The final padding class of the classifier is reserved
for copying. If its probability is `p(copy)`, the probability assigned to
`y` is `p(y) + p(copy) C(y)`. The copy distribution sums to one because
every query can see at least its own input. The true label enters only
when scoring the resulting distribution.

The sampler reserves the final slot for the copy gate and draws ordinary
tokens for the rest. With multiple prediction horizons the mixture applies
to the next token. Auxiliary predictions still use classifier scores.
Validation uses all classes and the same pointer as training. By default
its history resets at the start of each validation row.

For a Bfloat16 or FP8 training step, Fox splits the observed token's
gradient between its vocabulary row and the copy gate according to how
much each contributed to its probability. This gives one sparse
classifier pullback. Holding the split fixed gives the correct first
derivative and can change the last bits through rounding. Use
`Model.loss` with ordinary Bfloat16 gradients for higher derivatives.

The pointer materializes a square attention matrix per row, which can
be expensive at long contexts. Compare time to a common validation loss.

On the synthetic task, try

```sh
dune exec example/gpt/speedrun/train.exe -- -tiny -copy-head -context 40
```

## Varying residual width

Use `-width` to vary the number of attention heads and the feed-forward
width together. The default width is 768. At the default fourfold
expansion, each set of 128 channels adds one head and 512 hidden units per
feed-forward sublayer. In `-architecture mixed`
the five narrow blocks keep the same head count and halve the head depth.
With `-tiny`, the default is 16 channels and each head takes eight channels.

For example, try `-architecture mixed -width 512` for four heads and
2,048 hidden units, as in the [512-wide speedrun experiment](https://github.com/kimmichtank/modded-nanogpt/blob/a332fe7f98ec0903b6bf989d6ff06e5a7a615ff5/train_gpt.py#L212-L214).
This flag keeps Fox's optimizer and schedule unchanged. Compare validation
loss on the same tokens at a fixed time budget. A smaller model can train
on more tokens in that time and may need more updates to reach a given loss.

Use `-mlp-factor` to vary the ordinary feed-forward blocks independently of
the attention width. The hidden width is the residual width multiplied by
1, 2, 3 or 4 (default). For example, `-architecture mixed -width 768
-mlp-factor 2` gives each of the eleven MLPs 1,536 hidden units and keeps
the six attention heads. This changes the parameter count and requires a
fresh training run. At a fixed seed each expansion keeps the first rows of
its fourfold initialization. The same bias, precision and optimizer options
apply to all four settings.

## Compact feed-forward blocks

Use repeated `-compact-mlp` flags to reduce the hidden width of selected
MLPs. For example, this uses 512 hidden units in five MLPs and 2,048 in
the other six. To try 1,024 units on the same five layers, set
`-compact-factor 2`.

```sh
dune exec --profile release example/gpt/speedrun/train.exe -- \
  -cuda -architecture mixed -width 512 -optimizer normuon12 -record-rates \
  -compact-mlp 1 -compact-mlp 3 -compact-mlp 5 -compact-mlp 6 -compact-mlp 8 \
  -compact-factor 1 -batch 16 -accumulation 2 -steps 400 -shards 1 \
  -validation 4 -gap 25 -validation-f32
```

MLP indices are zero-based and must be in increasing order. The indicated
layers use `-compact-factor` independently of `-mlp-factor`. The compact
factor is a multiple of the residual width, either 1 (default), 2 or 3.
Every token uses the same two projections in a block. Both matrices share
one optimizer bank in `[hidden; width]` orientation. At the same seed, a
compact expansion takes the first rows of its fourfold initialization.
Initialization of the other layers stays fixed.

Compact blocks use squared ReLU and bias-free Bfloat16 products on the
full model. The `-bias` and `-fp8-mlp` flags still apply to ordinary MLPs.
The five positions follow the
[modded-nanoGPT expert experiment](https://github.com/KellerJordan/modded-nanogpt/pull/393).
That model routes tokens to one of eight 1,024-unit experts at residual
width 768. Here a single dense MLP tests the cost of reducing active width
without introducing routing.

## Score overlapping validation rows

Use `-validation-f32 -score-overlap` with an even validation context to
print a second loss named `overlap`. The ordinary `validation` score stays in
the log. Both use the same trained model, the full vocabulary and every
target in the same held-out prefix. Training and its timer are unchanged.
Elapsed time includes a second validation pass and its input preparation.

With 1,024 inputs per row, the ordinary evaluation starts over at
positions 1,024, 2,048 and so on. For the overlap score, keep the first
row in full. When the copy head spans a pair of rows, keep that whole
pair in full to avoid repeating the first half-row. A rolling tail links
every row in a group, so `-copy-tail` keeps the entire first validation
group in full. For each subsequent row, slide forward by 512 tokens
and score only the latter
half of each window. This gives the first predictions after each row
boundary more history. Each target contributes exactly once, even across
batches and replicas. For example, with four inputs the first three
windows contribute the following one-based targets.

| Input positions | Scored target positions |
|---|---|
| 0–3 | 1–4 |
| 2–5 | 5–6 |
| 4–7 | 7–8 |

As in the ordinary evaluation, the model can attend across document
markers. The optional suffix predictor still uses the original rows
and reports a separate score. With late weight averaging the additional
line is `averaged_overlap`.

This is [strided evaluation](https://huggingface.co/docs/transformers/en/perplexity).
Compare models at the same stride. A lower score from added context can
come entirely from the evaluation protocol.

## Sparse bigram and trigram embeddings

Try a small run with no dataset download.

```sh
dune exec example/gpt/speedrun/train.exe -- \
  -tiny -devices 1 -batch 4 -accumulation 2 -context 11 \
  -steps 10 -gap 5 -ngram-rows 256 -validation-f32 -prefetch
```

Each position looks up two vectors using the current input token and its
one or two predecessors. The hash starts fresh in every training and
validation row. It never reads the final target. The signed sum enters
the residual stream before layer 0 and before the feed-forward blocks
at zero-based indices 1, 4, 5, 9 and 10 when present. The gain is 0.05.
The [sampled-head record](https://github.com/KellerJordan/modded-nanogpt/blob/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short/ngram_table.py)
inspired the hashes and sign vectors. This experiment uses a fixed gain
and updates the table on every model step.

`-ngram-rows N` sets the capacity of **each** table. For example, at
width 512, `-ngram-rows 2097152` adds 4 GiB of Bfloat16 weights plus
32 MiB of optimizer state. The host compacts repeated row IDs across the
accumulation window. By default the device reads the table directly to form each
signed embedding. Once it has summed the gradients in Float32, it
reads the active weights again, together with their optimizer state.
A row has one second moment and a timestamp.
Missing rows stay untouched and decay their moment when next updated.
`-ngram-rate` sets the peak learning rate for the table, initially 0.56.

Use `-ngram-width D` with `-ngram-rows` to store `D` coordinates per row
and learn one map from the signed sum to the residual width. Any positive
width works. Try `-ngram-width 7` in the tiny example above to project
seven coordinates to sixteen. Narrower tables reuse the corresponding
prefix of each sign vector.
For example, at width 512, `-ngram-width 256` halves the weight storage
above to 2 GiB, keeps the 32 MiB of sparse optimizer state, and adds
131,072 dense weights. The projection uses the classifier's AdamW rate
and supplies all the injection sites. `-ngram-width 512` still learns a
square projection in this example. Omit the flag to inject directly.

With `-prefetch`, add `-ngram-prefetch` to upload the next batch's row
IDs and queue its embedding lookup after updating the current sparse
weights. This can overlap the lookup with the dense optimizer. The
queued lookup keeps its index arrays and summed embeddings on the
device. For device tables the deferred optimizer read avoids a separate copy
of the selected rows during gradient accumulation. At 262,144 targets
and width 768, that saves 768 MiB of weights and 4 MiB of optimizer
state. The trainer still waits at reporting boundaries.

### Keeping the table in host RAM

When scoring several validation batches, Fox prepares the next token
window and queues its sparse lookup while the current score runs.
It reads and releases the current score before computing the next
full-vocabulary projection. This applies to both host and device tables.
Each validation pass starts from the first window and drains its final
score before training resumes.

Add `-ngram-host` when the full table no longer fits on the device.
This works with or without lookahead. Try it with a projected table
and prefetched lookups on the CPU.

```sh
dune exec example/gpt/speedrun/train.exe -- \
  -tiny -devices 1 -batch 4 -accumulation 2 -context 11 -steps 10 -gap 5 \
  -validation-f32 -ngram-rows 256 -ngram-width 7 -ngram-host \
  -prefetch -ngram-prefetch
```

The host stores the same Bfloat16 weights and Float32 second moment
and last update for each row. The device still adds the signed
gradients across the whole accumulation window and runs the optimizer.
It keeps the latest update until the next update is queued. If a row
recurs, its lookup takes the latest weight **and both optimizer fields**
from the device. This lets a host write overlap the next step without
training on stale rows. The trainer finishes pending writes at each log
and before validation. The first pair of consecutive updates can compile
an extra lookup, including when the accumulation count changes.

Size the host table for `(2 × N + 256) × (2 × D + 8)` bytes with
`N` rows per order and `D` coordinates per row. Each update transfers
a padded batch of two rows per target in each direction. At 262,144
targets and width 256 that is 260 MiB each way. Allow room for a host
staging buffer of this size and overlapping batches on the device.
The transfers and random host accesses can make small tables slower.

### Hash keys and restrictions

The default hashes raw token IDs. Supply `-ngram-normal PATH` to normalize
only the hash keys with 50,304 little-endian uint16 IDs in vocabulary order.
For the short-track normalizer, convert its
[pinned map](https://github.com/KellerJordan/modded-nanogpt/blob/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short/norm_map_pr375.npy)
with NumPy.

```sh
python3 -c "import numpy as np; np.load('norm_map_pr375.npy').astype('<u2').tofile('normalized.bin')"
```

Use one device and `-validation-f32`. The sparse table is trained using
the current model weights and ordinary full-vocabulary validation.
Weight averaging, suffix scoring and overlapping validation windows are
unsupported in this mode.

## Training on packed documents

Run the small CPU example without a corpus.

```sh
dune exec example/gpt/speedrun/train_documents.exe
```

This example uses dense document attention on four ordinary token IDs and
the FineWeb start marker 50256. SGD trains the input embedding, classifier
and copy head. The sparse optimizer updates the active n-gram rows. Both
synthetic splits have one extra target at the end of each row. Each row
starts a fresh history, even if it starts inside a document. The extra
target never enters the block as an input.

- `Prediction.document_starts` marks raw BOS tokens. The attention block
  and copy head can see only the causal prefix of the current document.
  There are no absolute position embeddings.
- `Ngram.prepare_documents` detects the same boundaries before normalizing
  token IDs. It resets both the row selection and the sign code. The
  first token uses two reserved entries. The second can use a bigram.
- `Prediction.within_documents` gives zero weight to each prediction that
  reaches or crosses a start marker. It also replaces the ignored index
  with zero. The first weight controls both the token and the copy gate.
  This works for consecutive markers and for a final target that is BOS.

The three training horizons share a full classifier. Both training and
validation divide by the number of valid **next-token** labels in that
batch. Validation uses only the first horizon. Empty documents are allowed,
but a batch without any valid next-token labels is rejected. The example
has no padding, sampled classifier, cross-row copy, or suffix scoring.
Shared parameters and hash collisions remain part of training.

The existing `train.exe` benchmarks retain their original behavior. They
count BOS as a possible target, reset n-gram history at row boundaries,
and let the transformer attend across documents. Their reported losses
use a different set of targets.

## Score a document-local predictor

With `-validation-f32 -score-suffix`, validation also prints `suffix` lines.
The ordinary `validation` lines still measure the learned model. Training
does not use the suffix predictor.

For each input position, find the longest suffix of up to 16 tokens with
a previous continuation strictly before this position in the same
document and row. Each tied occurrence votes for its continuation.
Blend the resulting frequencies into the learned distribution with
weight `0.5 × (length / 16)^2.5`, or zero if nothing matched.
The target selects a bin after matching. It has no effect on the match
length, ties or weight.

This follows [the suffix experiment in modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt/pull/461).
Fox also supports it without a learned copy head and uses its usual
full vocabulary. Each evaluation uses one model forward pass. Elapsed
time includes CPU matching on the first pass and the transfer of the
two cached Float32 values per target on every pass. At 10,485,760
targets, the cache occupies 80 MiB of host memory.

## Try the options together

This short experiment exercises three prediction horizons, a learned
copy distribution, five smaller feed-forward layers and two vocabulary
sizes. It consumes 65,536,000 training targets on one GPU. Use a machine
with a CUDA backend that supports FP8. The two evaluation lines use the
same full vocabulary even when the training classifier is sampled.

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  dune exec --profile release example/gpt/speedrun/train.exe -- \
    -cuda -devices 1 -batch 16 -accumulation 4 -steps 1000 -shards 1 \
    -gap 200 -validation 80 -validation-f32 -score-suffix -seed 1337 \
    -architecture mixed -width 512 -compact-factor 2 \
    -compact-mlp 1 -compact-mlp 3 -compact-mlp 5 -compact-mlp 6 -compact-mlp 8 \
    -copy-head -bias -optimizer normuon12 -record-rates -shard-local \
    -mtp-schedule-steps 1000 -sampled-classes 8192 -sampled-updates 650 \
    -sampling corrected -fp8-head full -fp8-mlp full -fp8-lagged \
    -fp8-qkv full -fp8-attention-output full -fp8-updates 800
```

The sampler always includes the observed targets and the copy gate.
The inclusion correction therefore cancels in the ratio of gate and
target probabilities. Compute that ratio from the two bounded scores,
leaving the CUDA loss free to fuse the correction with normalization
over the sampled vocabulary.

## Evaluating an average of late weights

Add `-tail-window 250` to a complete run to evaluate a second set of
weights after the final update. The `validation` lines always use the
current model. The extra `averaged` line includes the cost of preparing
the alternative weights in training time and of evaluating both models
in elapsed time. With `-score-suffix` the alternative also reports
`averaged_suffix`. A prefix run that stops before `-schedule-steps` does
not evaluate the average.

The first update of the window seeds an independent snapshot on each
device. Every fourth update thereafter moves this snapshot 4/53 of the
way toward the current projections, token embeddings and output table.
At the end, use the averaged projections and mix 65% of each averaged
vocabulary table with 35% of its current value. Restore each tensor's
Frobenius norm to its current norm. If the mean cancels exactly, retain
the current tensor. Gains, biases and the copy predictor stay unchanged.

This adapts [ANVIL2's late weight averages](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/tail_average.py)
to a single cadence and one accumulator per projection bank or table.
The moving average uses Float32 and occupies roughly one extra copy of
the decoder. Its value depends on the learning rate schedule. Measure
the final loss and runtime together before adopting it.

## Sharing vocabulary weights

Try `-tie-steps 1225` on a 1,500-update schedule. The first 1,225
updates learn one table for token lookup and prediction. The remaining
275 let the two tables specialize. Use the schedule length to keep
them tied throughout. The default is zero, with independent tables
from initialization.

This adapts [the early tying in ANVIL2](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/config.py#L67-L71).
The classifier starts with standard deviation 0.005 in a tied run.
The embedding is 200 times the classifier, preserving its usual unit
scale. The gradient of the shared table is the classifier gradient
plus 200 times the lookup gradient. AdamW updates it once at the
classifier rate. In embedding units the bias-corrected first and second
moments are the shared estimates divided by 200 and 40,000 respectively.
With `-longer-head-memory`, Fox also adjusts the stored second moment for
the embedding's different bias correction. Both optimizers retain this
history and the same step counter when the tables separate.

Fox stores both views and their optimizer states, so the parameter
count in the log includes both tables. The number of independent
weights during the tied phase is smaller by the vocabulary size times
the width. The first independent update compiles another optimizer
step. The model and its gradient scan keep the same shapes.
