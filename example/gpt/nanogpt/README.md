# Train nanoGPT on Tiny Shakespeare or OpenWebText

For a small byte-level example with bounded prefetch, JSON logging and
background checkpoints, see [streaming training with Async](stream/README.md).

Train the [character-level nanoGPT](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py)
from the Fox root after following the [CUDA setup](../../../README.md#device-values-and-cuda).
Use its `ox` and `cuda_work` variables below. The wrapper supplies the CUDA
libraries to the trainer and all its workers.

```sh
opam exec -- dune build --profile release example/gpt/nanogpt/run/train.exe
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  _build/default/example/gpt/nanogpt/run/train.exe -cuda -checkpoint best.fox
```

The first run fetches the shared Tiny Shakespeare corpus. Omit the checkpoint
flag to skip writes, or append `-steps 10 -eval-iters 2` for a quick check.
The shorter run keeps the learning-rate schedule intact. The example defaults
to Bfloat16 products with Float32 master parameters, residuals and optimizer
state. Pass `-float32` for Float32 products.

With Bfloat16 products, `-bf16-residual` also stores the activations between
blocks and adds residual branches in Bfloat16. This reduces memory traffic
and changes rounding at each block. Layer normalization statistics,
parameter gradients and optimizer state stay in Float32. Use the same
option for training, evaluation and resume.

For the [B300 runs](../../../benchmarks/nanogpt/throughput.md), add
`-fused-attention -fused-layer-norm` for either preset and `-online-loss`
for GPT-2. Use the same flags for evaluation and resume. These are opt-in
CUDA kernels. The ordinary layers still work on CPU.

With CUDA and the default precision, `-fused-layer-norm` combines Float32
normalization with the cast into each Bfloat16 projection. XLA compiles the
Triton kernels directly from [source](../../../lib/jit/kernels). The formulas
are the same, but parallel sums can round differently. Reuse the flag when
evaluating a saved model.

By default XLA's allocator can grow to 75% of each GPU's memory.
Use `-memory-fraction 0.5` to lower that limit on a shared GPU.
On a dedicated GPU, `-memory-fraction 0.9` can make room for a larger
microbatch. Leave space for the CUDA context and library allocations
outside XLA's allocator.

## Run several updates per call

With one microbatch per optimizer update, try `-updates-per-call 10`.
This is useful when the host spends much of its time launching a small
model. For the two-GPU example, install the launcher with `opam install openxla_run`, then run

```sh
train=_build/default/example/gpt/nanogpt/run/train.exe
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1 -- "$train" -distributed \
  -fused-attention -fused-layer-norm -updates-per-call 10
```

The host prepares ten batches with their own dropout keys and learning
rates. [Fox.pmap_scan](../../../lib/jit/parallel.md) runs all ten updates
on the device, including gradient averaging, clipping and AdamW at every
step. Each worker reads one vector of losses and checks every entry.
A larger group delays error reporting and needs more input storage.
Training defaults to one update per call.

The trainer shortens a group at a log, evaluation or stopping point. Each
distinct length can trigger compilation, so choose a length that divides
the reporting intervals. Checkpoints use the same step numbers and file
format. The first timing line includes compilation and the entire first
group. For GPT-2 with gradient accumulation, leave the group size at one.

## Group evaluation batches

`-eval-batches-per-call 5` evaluates five consecutive batches in one
forward pass. The default is one. Each replica draws the same windows in
the same order either way. The trainer weights the last group by the
number of batches it contains. Choose a divisor of `-eval-iters` to
avoid compiling a second shape for a shorter group.

This can speed up validation on small models. A larger batch needs
more activation memory, and the reduction order can change the last
digits of the loss. The training batch and the number of evaluations
stay the same.

## Train on several GPUs

Use the [NCCL-enabled CUDA build](../../data_parallel/README.md) and choose
one of these launches. Both run ten updates, splitting 64 Shakespeare windows
into 32 per GPU.

```bash
train=_build/default/example/gpt/nanogpt/run/train.exe

# One process with two GPUs
"$ox/tools/with-cuda" "$cuda_work" opam exec -- "$train" -devices 0,1 -steps 10 -eval-iters 2

# Two processes with one GPU each
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1 -- "$train" -distributed -steps 10 -eval-iters 2
```

With four GPUs, each of two workers can own two devices. The same global
batch of 64 windows now gives each GPU 16 windows.

```bash
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1,2,3 --devices-per-process 2 -- \
  "$train" -distributed -steps 10 -eval-iters 2
```

If the GPUs wait for the host to launch work, try letting PJRT queue launches
on a separate CPU thread per local GPU.

```sh
PJRT_GPU_ENABLE_ASYNC_DISPATCH=1 "$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  "$train" -devices 0,1 -steps 22 -log-interval 2 -eval-iters 1
```

Compare `tokens_per_s` after warmup with the same command and the flag set to
`0`. The effect depends on the hardware and workload. You can also prefix the
worker commands above with the same setting. `openxla-run` forwards it to
each worker.

When using `openxla-run`, pass `-distributed` to the trainer. Each worker uses all
its assigned GPUs. The trainer checks the flag before loading data so separate
workers cannot accidentally train independent models and save to the same path.
The same flags work with `-openwebtext`. The global `-batch-size` must divide
evenly among the GPUs. For example, `-batch-size 24 -gradient-accumulation-steps 20`
on two GPUs gives each one 12 windows per microbatch and still trains on
491,520 tokens per update. Throughput counts the global tokens once.

By default each replica holds the whole model and both Adam moments. It sums
gradients locally across microbatches. [The update](run/nano_step.ml) averages
those gradients across GPUs **before** clipping and AdamW. Training and
validation report mean losses across the same replicas.

Add `-shard-optimizer` to any launch to split both Adam moments across GPUs.
Each GPU still holds the weights and any accumulated gradients. On two GPUs,
the weights and moments together take about a third less space per GPU.
Each device updates its slice of the averaged gradients using one global
clipping factor. Gathering the updated weights can slow training, especially
over PCIe. See the [small example](../../data_parallel/README.md) to compare
the optimizer states directly.

The sampler constructs Shakespeare IDs from the same alphabet as the embedding.
For GPT-2 it checks every sampled ID, including each final target, before upload.
The trainer uses these bounds to avoid copying and scanning the windows a second
time or waiting for a device check. If you replace the sampler, set
`check_indices` to `true` in
[`train.ml`](run/train.ml) unless the replacement enforces the same bounds.

Before the first validation, workers compare the model, precision and sharding flags,
batch and accumulation sizes, token counts, sampling seed, saved step and
training schedule. A mismatch stops the job and names the differing field.
This runs once per multi-process launch. Use the same binary, the same
corpus and, when resuming, the same checkpoint on every worker. The check
does not compare file contents, local paths or environment variables.

Pass `-checkpoint` on every worker or omit it everywhere. Process zero reports
progress, decides when validation improved and writes the checkpoint. Workers
reassemble sharded moments one tensor at a time. Process zero needs enough
host memory for the full model and both moments. The file includes them all,
so a job can resume with a different number of GPUs or with sharding turned off.

Sampling preserves the original global windows. Dropout uses separate streams
per replica. Keep the replica count, batch size and accumulation settings fixed
to reproduce the same windows and masks on resume. Changing sharding or
collective reductions can change rounding.

For a repeatability check on the same GPUs, set
`XLA_FLAGS=--xla_gpu_deterministic_ops=true` before launching both jobs.
Rebuild the CUDA plugin at the pinned revision. An older plugin can fail
when two attention layers need the same deterministic backward graph.
On Blackwell GPUs such as the B300, omit `-fused-attention` for a
deterministic Shakespeare run. With the pinned cuDNN, deterministic
attention with dropout fails at compile time on this hardware. The GPT-2
preset has no dropout. The flag can change kernel selection and throughput.

## GELU approximation

The default MLP uses the reference model’s erf GELU. Pass `-tanh-gelu`
to approximate it with tanh for both training and evaluation. This changes
the activation and its gradient, so report these runs separately and reuse
the flag when loading a checkpoint. With `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`,
XLA can fuse the first projection and activation into a cuBLASLt kernel.
During training that kernel also saves the preactivation for the gradient.
This XLA flag affects all matrix products. Keep it fixed when comparing
the two activation functions.

## Tiny Shakespeare

The reference reports a best validation cross entropy of 1.4697 nats per
character. Look for the first `validation` line with `val` at or below that
threshold. Each validation includes 200 random batches on each split, every
250 updates including step zero. Training eventually overfits this small
dataset. The last validation can be worse than the best checkpoint.

The timer starts before client initialization. Elapsed time includes
compilation, training, evaluation and all earlier checkpoint writes. Training
time includes the first compiled update and excludes validation. Both loops
read every loss and wait for completion at the end of each interval.

### Recipe

- Sample 64 windows of 256 characters per update from the first 90% of
  the corpus. Hold out the final 10%. All splits use the same 65 characters.
- Use six blocks, six attention heads, width 384, trainable layer normalization
  gains, no bias, tied token embeddings and dropout of 0.2.
- Run 5,000 updates of AdamW with betas 0.9 and 0.99. Clip the global gradient
  norm at 1. Decay only the matrices at 0.1. Warm up for 100 updates, then
  decay the learning rate from 0.001 to 0.0001 on a cosine schedule.
- Set `-seed` to change initialization, sampled windows and dropout. Fox and
  PyTorch use different random streams and floating-point kernels. Their
  curves will differ even with the same seed.

### Optional weight averaging

To test averaging on Shakespeare, add `-tail-start 1000`. The first snapshot
copies the Float32 weights after update 1,000. Every fourth update after
that, move the average 4/53 of the way toward the new weights. This applies
one [modded-nanogpt averaging rule](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/tail_average.py#L30-L103)
to all parameters. The original uses several rules for different groups.

The optimizer keeps training the live weights. Validation, including the
reported training-split estimate and best-checkpoint selection, uses the
latest average once available. At step 1,250 the last sample is 1,248.
Averaging costs one extra copy of the parameters per replica. Grouped
updates stop at sample boundaries. To compare runs, use the same seed and
`-updates-per-call 4` throughout.

### Check the saved model

```sh
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  _build/default/example/gpt/nanogpt/run/train.exe \
  -cuda -resume best.fox -eval-only
```

After the first sample, checkpoints also contain the moving average.
Repeat `-tail-start N` when loading them. Earlier checkpoints keep the
ordinary format and can begin averaging at any future update.

The checkpoint contains weights, AdamW moments, the completed update number
and the seed. Reuse the original batch size, evaluation interval, number of
evaluation batches and precision to draw the same windows and compare losses.
Different GPU kernels may round differently. Omit `-eval-only` to continue
the original schedule. The saved seed takes precedence over `-seed`, and
`-steps` is the total number of updates including those already completed.

## GPT-2 on OpenWebText

Prepare the [uint16 token files](data/README.md#openwebtext) or use the
[one-shard pilot](data/README.md#smaller-throughput-trial). Pass their
directory to select the [124M training preset](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_gpt2.py).
For a short comparison, pass the same absolute path to the `corpus`
directory to both implementations.

```sh
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  _build/default/example/gpt/nanogpt/run/train.exe \
  -cuda -openwebtext /absolute/path/to/corpus -steps 60 \
  -eval-interval 20 -eval-iters 3 -log-interval 2 \
  -fused-attention -fused-layer-norm -online-loss
```

Each update accumulates 40 microbatches of 12 windows of 1,024 tokens
on one GPU, for **491,520 tokens per update**. For less device memory, try
`-batch-size 2 -gradient-accumulation-steps 240`. To compare with another
implementation, match both values and reuse the same files. A smaller
product changes the effective batch and the number of tokens seen during
warmup.

For more than one microbatch the trainer uploads the sampled windows for
one update together. [A device loop](run/nano_step.ml) accumulates the
gradients and loss in order. Only one microbatch of activations is live
at a time. The replicas synchronize the sums once before clipping and
AdamW. The default 40 microbatches use about 3.8 MiB of token IDs in
total, including the final target in each window.

On CUDA, add `-online-loss` to compute the softmax normalizer in one pass
over each row of Bfloat16 logits. The kernel accumulates in Float32. It can
change the last bits of the loss because it sums the classes in a different
order. Keep the default for a small vocabulary such as Tiny Shakespeare.

The online kernel supports more than 2^31 logits. On a larger GPU,
`-batch-size 48 -gradient-accumulation-steps 10` keeps the same token count.
Each BF16 logits tensor alone then occupies 4,716 MiB.

The model uses 12 layers, 12 heads, width 768, tied input and output
embeddings, a padded vocabulary of 50,304, no biases and no dropout.
AdamW uses betas 0.9 and 0.95. The learning rate warms up to 0.0006 over
2,000 updates and decays to 0.00006 over the rest of the 600,000-update
schedule. Evaluation defaults to 200 batches per split every 1,000 updates.

The checkpoint contains the step, seed, parameters and optimizer state.
To reevaluate a saved GPT-2 checkpoint, repeat the data path, model flags,
batch size and evaluation settings. Replace `-checkpoint FILE` with
`-resume FILE -eval-only`. Keep the accumulation count when resuming
training so the batch size and sampling sequence stay consistent.

Each `update` line reports the mean loss over that update's microbatches.
`tokens_per_s` counts all training tokens since the previous line and
includes sampling, transfer, gradient accumulation, clipping and AdamW.
Skip the first update when measuring steady throughput because it includes
compilation. Evaluation and checkpoint writes are excluded. A few updates
on a shard check throughput and numerical stability. Reproducing the
reference validation loss requires the full dataset and training run.

## Fused attention

Add `-fused-attention` to use cuDNN causal attention with CUDA and
Bfloat16 products. This requires the matching OpenXLA CUDA plugin with
cuDNN 9.29 or a later 9.x release. The default implementation uses ordinary
Fox operations and also runs on the CPU.

The fused kernel uses Float32 softmax and regenerates the same dropout
mask during the backward pass from a fresh per-layer, per-step key.
Rounding and random samples depend on the kernel. At the Shakespeare
dropout rate of 0.2, cuDNN 9.29 dropped about 51/256 of visible entries on
a B300. On an RTX 4090 the rate was closer to 0.2, but the kernel shared
some mask decisions across query rows. Use the default attention path for
independent dropout decisions per entry. Evaluation disables attention
dropout in both paths.

## Choose a short GPT-2 schedule

The standard GPT-2 run warms up for 2,000 updates and decays over the
original 600,000-step schedule. Using `-steps` alone stops at a given
update and keeps those rates. For a complete shorter schedule, try

```sh
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  _build/default/example/gpt/nanogpt/run/train.exe \
  -cuda -fineweb-shards 1 -sequential -batch-size 16 \
  -gradient-accumulation-steps 4 -schedule-steps 1000 \
  -warmup-steps 40 -peak-lr 0.0006 -eval-interval 200 -eval-iters 16 \
  -fused-attention -fused-layer-norm -online-loss
```

This trains on 65,536,000 next-token targets. With a short schedule,
warmup defaults to 2% of the updates rounded down. AdamW reaches its
peak rate (default 0.0006) on the next update. Cosine decay reaches
one tenth of the peak at the final update. Use the same schedule flags
when resuming. Set `-steps` separately to stop partway through.

## Try Muon on hidden matrices

Append `-muon-lr 0.025` to the short GPT-2 command to try a separate
peak learning rate for the hidden matrices. Repeat the same experiment
without this flag for an AdamW control. Keep the seed, data order, token
count and validation windows fixed. Compare validation loss at the same
update and elapsed time to the same loss. A more expensive optimizer
needs to save enough updates to offset its cost.

Each layer contributes six matrices. The optimizer splits Q, K and V
and applies [Muon](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/train_gpt_simple.py#L163-L188)
to each of them, the output projection and both MLP projections.
It uses Nesterov momentum 0.95, decoupled weight decay 0.05 and five
[Polar Express iterations](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-09-29_PolarExpress/0e3f0af5-ad08-47a6-813d-0c709b50d422.txt#L376-L416).
The iterations use Bfloat16 products even with `-float32`. Master weights,
velocity, norm calculation and the final update stay in Float32.

The matching OpenXLA adapter preserves rounding in a Float32 →
Bfloat16 → Float32 conversion. The matrix product and its linear
term see the same rounded operand. CPU and GPU reductions can still
round differently.

AdamW still trains the tied token embedding and output head, positions
and normalization gains. Both optimizers use the same warmup and cosine
schedule relative to their own peaks. All gradients are averaged across
replicas and clipped together before either update. Each replica needs
whole matrices for Muon, so omit `-shard-optimizer`. A Muon checkpoint
stores its own velocity and the AdamW moments for the remaining weights.
Use the same `-muon-lr` when resuming.

## Sample the output vocabulary early in training

Add `-sampled-classes 12288 -sampled-updates 600` to the short run above to
try a cheaper training objective through update 600. Each local microbatch
keeps every distinct target and fills the remaining slots with other token
IDs. The final projection reads only those rows of the tied embedding.
Validation always uses the full vocabulary. Compare validation loss, since
the training losses on either side of the switch have different denominators.

This experiment follows the [modded-nanoGPT sampling idea](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/sampled_softmax.py).
Fox derives the negative classes from the replica and absolute microbatch
number, so resuming needs no extra random state. Use the same flags on resume.
A batch with too many distinct targets raises before dispatch. With multiple
processes, reserve at least one slot per local prediction to make that
overflow impossible on every worker.
