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
Their reductions and gain gradients use Float32. Keep a fixed microbatch size
and device count when comparing learning curves. Changing the order of the
reductions can affect the last digits and eventually the training trajectory.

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
