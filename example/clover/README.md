# CloverLM

[CloverLM](https://openreview.net/pdf?id=GxjVGa6QeF) is a decoder-only
Transformer trained on ClimbMix. This example follows the
[training code at 806f1759](https://github.com/IST-DASLab/CloverLM/tree/806f17598423b8a34a692578b324a691cb5c8c94).
The report reverses the head counts in one sentence. The
[implementation](https://github.com/IST-DASLab/CloverLM/blob/806f17598423b8a34a692578b324a691cb5c8c94/src/models/transformer.py)
uses 28 query heads sharing 7 key/value heads.

| Configuration | Blocks | Width | Query / KV heads | Context | Vocabulary |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 2 | 32 | 4 / 1 | 16 | 64 |
| `probe` | 1 | 512 | 4 / 1 | 128 | 32,000 |
| `scaled` | 29 | 512 | 4 / 1 | 1,024 | 32,000 |
| `reference` | 29 | 3,584 | 28 / 7 | 1,024 | 32,000 |

The reference configuration has 4,026,219,820 trainable parameters. Each block
rotates query and key pairs with base 1,024, normalizes each head to unit length
and learns a separate attention scale per query head. Both attention and the
squared-ReLU MLP apply RMS normalization before adding their residual. The final
normalization feeds a classifier tied to the token embedding.

Float32 and Bfloat16 modes keep Float32 master weights. A custom
[`Projection`](clover_model.mli) can replace the six block projections while
leaving the classifier in Bfloat16. It receives a distinct random key for every
projection. Recomputing a checkpointed block reuses those keys. The published
training run used Quartet II NVFP4. The built-in Float32 and Bfloat16 modes
provide baselines for checking the model.

With `-fused-attention`, cuDNN receives the original shared key and value
heads. Training requires Bfloat16, at least two time steps and a head depth
divisible by eight and at most 128. Fox multiplies each normalized query
by its learned scale and by
`sqrt(depth)` before rounding to Bfloat16 to cancel cuDNN's fixed scaling.
The portable path applies the learned scale in Float32 after the query-key
product. The two paths can differ in rounding, including when summing
gradients into shared heads.

## Train

Run the tiny model on a periodic test stream or inspect the full recipe without
allocating any parameters.

```sh
dune exec example/clover/run/train.exe
dune exec example/clover/run/train.exe -- -preset reference -describe
```

For a quick GPU run on real tokens, [prepare the sample](data/README.md)
or convert the authors' pretokenized streams.

```sh
dune exec example/clover/run/train.exe -- -preset probe -data /path/to/climbmix \
  -cuda -fused-attention -online-loss -remat -micro-batch-size 8 -batch-size 32
```

To exercise the full layer count and context length on a smaller GPU, use
`-preset scaled` and omit both batch-size flags. This runs 200 updates of 8,192
tokens each at width 512 and scores eight fixed validation windows. Earlier
RTX 4090 runs scored one window of 1,024 targets from the ClimbMix sample.
Validation loss fell from 10.54 to 7.95 nats per target with grouped cuDNN
attention. A run that repeated the key and value heads reached 7.87 on
the same window. These runs check the 29-layer training loop on 1,638,400
sampled tokens. They cannot isolate the effect of the attention kernel or
predict the final loss of the 4B model.

### Quartet II

Pass `-precision quartet` to train the six internal projections of each
block with [NVFP4 products](../../lib/README.md#nvfp4-projections). The
tied vocabulary projection still uses Bfloat16. The trainer derives a
separate key for each update, replica, microbatch, block and projection.
The `probe`, `scaled` and `reference` presets have the required multiples
of 128. For example, run the following on a CUDA GPU.

```sh
dune exec example/clover/run/train.exe -- -preset probe -data /tmp/clover-data \
  -cuda -precision quartet -fused-attention -online-loss -remat \
  -micro-batch-size 8 -batch-size 32 -steps 20
```

For a paired baseline change only `-precision quartet` to
`-precision bfloat16`. The Float32 master weights and optimizer state
have the same shapes in both cases.

### Optimizer and distributed training

The trainer averages gradients across microbatches and replicas. It uses Adam
with betas 0.9 and 0.95, epsilon 0.000001, zero weight decay and no clipping.
Each device accumulates gradients and applies Adam in one compiled update.
Weights and moments stay on the devices between updates. Validation scores
one fixed global batch in microbatches of the same size as training. At a
fixed `-batch-size`, changing `-micro-batch-size` or the replica count
preserves the validation windows. Losses can still differ due to reduction
order or the activation scales used by Quartet.

Rates include sampling and synchronized updates. The first update includes
compilation. The rate excludes validation and checkpoint I/O.

For new runs, `-device-init` sends the same scalar key to every replica.
Each replica creates its Float32 weights and zero moments locally. With
`-shard-optimizer` it allocates only its part of each moment. This saves
about 45 GiB of host tensors in the reference configuration. The device
sampler uses a different Gaussian stream from the default host initializer.
Keep this option fixed when comparing two training runs.

On resume, Fox traces the initializer to check the expected names, shapes and
types. This avoids initializing another full model and two sets of moments
just to describe the checkpoint. Each worker still reads the saved weights
and both complete moments into host memory, about 45 GiB at reference size.
With `-shard-optimizer`, the optimizer shards its moments again during upload.

For the reference model size, start with a single Bfloat16 update on a machine
with enough memory. When using host initialization, the weights and both Adam
moments together take about 45 GiB per process on the host. Training also
requires device space for the gradients,
activations and compiled programs.

```sh
dune exec example/clover/run/train.exe -- -preset reference -data /path/to/climbmix \
  -devices 0,1,2,3 -precision bfloat16 -fused-attention -online-loss -remat \
  -shard-optimizer -device-init -steps 1
```

Use `-devices 0,1,2,3,4,5,6,7` for the original eight-way split. For
multi-process training, run the built executable under `openxla-run` and
replace its `-devices` argument with `-distributed`. Each worker needs the
same data and, when resuming, the same checkpoint.

Omitting `-steps` runs the entire preset. A shorter run keeps the original
learning-rate schedule. With `-checkpoint FILE`, the reference preset saves
every 20,000 updates and at the end. Use `-resume FILE` to restore all weights,
Adam moments, the seed and the completed step count. Keep the same batch and
replica layout. `-steps` includes completed updates.

## Scan the layers

With `-scan`, each block field gets a leading layer axis. The host initializer
stacks these fields once. Add `-device-init` to build them directly on each
replica. A loop initializes one layer at a time with the same six projection
keys used by the unrolled device initializer. The weights and Adam moments keep
that layout between updates.
The layer loop carries the evolving hidden state. Each iteration reads its own
weights and six projection keys. Add `-remat` to replay a block from its input
during backpropagation. The input stack already contains the layer weights.
Use the same `-scan` setting when resuming from a checkpoint.

```sh
dune exec example/clover/run/train.exe -- -scan -device-init -remat -steps 8
dune exec example/clover/check/layers.exe -- -layers 8
```

The second command compares unrolling, a scan and a checkpointed scan using
identical weights and a two-sequence batch. It adds a diagnostic scalar from
each layer to exercise gradients of stacked outputs. This scalar is the mean
squared hidden activation weighted by the shared final gain, with a coefficient
of 0.01 in the loss. The trainer uses the original language modeling loss.

The check prints Fox graph sizes, elapsed seconds for tracing, XLA lowering
plus compilation and one blocking host-to-host call, then the absolute loss
and largest absolute parameter-gradient differences from unrolling. The CPU
case uses Float32 at the tiny width. Add `-cuda` for Bfloat16 projections
and fused attention at width 512 and context 128. Weight initialization and
stacking precede the measurements. For timing independent of run order, use a
fresh process per `-mode unrolled`, `-mode scan` or `-mode remat`. To inspect
the optimized loop and static memory plan separately, set `XLA_FLAGS` to
`--xla_dump_to=/tmp/clover --xla_dump_hlo_as_text --xla_dump_hlo_module_re=xla_call`.
Dumping the graph adds work to compilation.

## Check against PyTorch

The normal Fox test suite runs without Python. For a separate numerical check,
use PyTorch and a local checkout of the pinned CloverLM revision.

```sh
dune exec example/clover/check/parity.exe | \
  python example/clover/check/compare.py /path/to/CloverLM
```

This loads the exact same weights into the upstream PyTorch model, including
the tied embedding. It compares every logit, the mean next-token cross-entropy
and every parameter gradient in a small two-block Float32 model. The check
uses the upstream PyTorch attention path on CPU with Quartet disabled.

## Input and schedule

Use a directory with `train.bin` and `val.bin`. Each file is a flat sequence
of little-endian uint16 IDs without a header. The
[upstream tokenizer](https://github.com/IST-DASLab/CloverLM/blob/806f17598423b8a34a692578b324a691cb5c8c94/src/train.py)
uses the 32,000-entry TokenMonster vocabulary with end-of-text ID 14,199.
Keep the original document separators in the stream. The reader maps each
file and checks IDs as it samples, so startup does not scan the corpus.

During training each replica samples contiguous windows with replacement.
The sampler follows
[the reference data loader](https://github.com/IST-DASLab/CloverLM/blob/806f17598423b8a34a692578b324a691cb5c8c94/src/data/utils_data.py)
with seed `654356 + replica * 2097593`. Validation uses a separate stream
with seed `654356` and splits its first global batch evenly across replicas
in rank order. Tests check window starts against
PyTorch 2.7.1's CPU `torch.randint` for both short and large streams.

The reference batch comprises 512 sequences of 1,024 predictions. Eight
replicas each process two microbatches of 32 sequences before each update.
The `590000` updates total 309,329,920,000 predicted tokens. The learning rate
rises from 0.000003 to 0.003 over 2,000 updates, stays level, then falls
linearly over the last 20,000 updates.
