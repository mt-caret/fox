# Reproduce nanoGPT on Tiny Shakespeare

Train the [character-level nanoGPT](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py)
from the Fox root after following the [CUDA setup](../../../README.md#device-values-and-cuda).

```sh
opam exec -- dune build --profile release example/gpt/nanogpt/run/train.exe
opam exec -- _build/default/example/gpt/nanogpt/run/train.exe -cuda -checkpoint best.fox
```

The first run fetches the shared Tiny Shakespeare corpus. Omit the checkpoint
flag to skip writes, or append `-steps 10 -eval-iters 2` for a quick check.
The shorter run keeps the learning-rate schedule intact. The example defaults
to Bfloat16 products with Float32 master parameters, residuals and optimizer
state. Pass `-float32` for Float32 products.

## What to compare

The reference reports a best validation cross entropy of 1.4697 nats per
character. Look for the first `validation` line with `val` at or below that
threshold. Each validation includes 200 random batches on each split, every
250 updates including step zero. Training eventually overfits this small
dataset. The last validation can be worse than the best checkpoint.

The timer starts before client initialization. Elapsed time includes
compilation, training, evaluation and all earlier checkpoint writes. Training
time includes the first compiled update and excludes validation. Both loops
read every loss and wait for completion at the end of each interval.

## Recipe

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

## Check the saved model

```sh
opam exec -- _build/default/example/gpt/nanogpt/run/train.exe \
  -cuda -resume best.fox -eval-only
```

The checkpoint contains weights, AdamW moments, the completed update number
and the seed. Reuse the original batch size, evaluation interval, number of
evaluation batches and precision to draw the same windows and compare losses.
Different GPU kernels may round differently. Omit `-eval-only` to continue
the original schedule. The saved seed takes precedence over `-seed`, and
`-steps` is the total number of updates including those already completed.
