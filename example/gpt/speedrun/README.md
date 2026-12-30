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

This Fox variant omits biases. It keeps Float32 master weights and optimizer
state, accumulates **mean** gradients, and reads consecutive tokens across
shards. CUDA uses Bfloat16 activations and an online loss over Bfloat16
logits. Hidden matrices use five iterations of the Polar Express approximation
in Muon. Embeddings, classifier and normalization gains use AdamW. These
choices affect the learning curve. Compare against a rerun of this recipe
when measuring an optimization.
