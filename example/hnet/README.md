# H-Net on raw bytes

This example trains [one-stage H-Net](https://arxiv.org/abs/2507.07955)
from scratch. It reads arbitrary bytes, learns which ones begin a chunk
and predicts the next byte at every position.

## Try it

Run a small CPU check on Tiny Shakespeare from the repository root.

```bash
opam exec -- dune exec example/hnet/train.exe -- \
  -profile tiny -batch 2 -context 16 -steps 20 -eval-batches 2 -capacity 3
```

On one CPU run the held-out loss went from 7.99 to 7.46 bits per byte.
Ten updates used three slots and ten needed all 16. For a longer check
on CUDA, try the following on the same dataset.

```bash
opam exec -- dune exec example/hnet/train.exe -- \
  -cuda -bf16 -fused-attention -profile small -batch 8 -context 128 \
  -steps 200 -eval-batches 4 -bucket 32
```

One RTX 4090 run went from 8.01 to 3.19 bits per byte on 4,096 held-out
targets. The model averaged 4.48 bytes per chunk in training. Padding
brought the Transformer sequence length to 43% of the input length on
average. The updates compiled four distinct shapes (`first_uses`).

## Compare with a byte Transformer

Use the same file, seed, batch and context for both runs. This command
trains a 19.69M parameter H-Net for 32,768,000 byte predictions.

```bash
opam exec -- dune exec example/hnet/train.exe -- \
  -cuda -bf16 -fused-attention -profile medium -data corpus.txt \
  -context 512 -batch 16 -steps 4000 -eval-batches 8 \
  -learning-rate 0.0006 -seed 1337 -capacity 160
```

For a flat Transformer, replace `-capacity 160` with one of the following.

| Arguments | Layers | Width | Heads | Parameters | Match |
| --- | ---: | ---: | ---: | ---: | --- |
| `-model flat -layers 11` | 11 | 384 | 6 | 19.67M | Parameter count |
| `-model flat-narrow` | 10 | 256 | 4 | 8.04M | Approximate matrix arithmetic |

All three models predict the same 256 classes. Training samples windows
with replacement from the first 90% of the file.
Validation uses fixed, evenly spaced windows with disjoint targets in
the final 10%. The split is by byte and can fall inside a document.

Compare `valid_bpb` at equal `train_bytes` and at equal `elapsed_s`.
The initial evaluation and ten further evaluations score only
next-byte cross-entropy. The training objective adds 0.03 times the
[ratio loss](chunking.ml) to steer the model towards `-target` bytes
per chunk (default 6). AdamW uses global gradient clipping at 1,
10% warmup and cosine decay to 10% of the peak rate. The outer stages
use the learning-rate multiplier from Appendix C. These short runs
use a different schedule and corpus from the paper.

### Estimating matrix arithmetic

The [paper's Table 1](https://arxiv.org/pdf/2507.07955#page=11)
uses narrower byte baselines to match compute. At context 512 the
narrow model uses about 55.7M matrix multiply/add FLOPs per byte
including training, compared with 130.4M for the wider flat model.
H-Net uses about 55.6M if 6% of updates need the full 512 slots and
the rest fit in 160. The actual fraction depends on the data and
learned boundaries.

For a Transformer layer with width `d`, hidden width `h` and sequence
length `s`, count `4*d² + 3*d*h + d*(s+1)` multiply-adds per position.
This covers attention projections, the gated MLP and ideal causal
attention. Count two FLOPs per multiply-add and three products for a
differentiated matrix multiply. Include the byte classifier.

For medium H-Net, multiply the ten inner layers' cost by `s/512`.
The four Mamba-2 layers, router, skip projection and classifier add
2,320,128 multiply-adds per byte before differentiation. Planning adds
another 1,159,936 in the forward pass only. These estimates exclude
elementwise work, sorting, optimizer updates, recomputation within
kernels and transfers. Use the measured times to compare GPU cost.

## Dense product precision

With `-bf16`, the Transformer and Mamba-2 projections and byte
classifier use Bfloat16 inputs. Their matrix products return Float32,
so Fox computes both backward matrix products in Float32 before
rounding gradients back to the input type.

Replace `-bf16` with `-bf16-products` to round the matrix product
itself to Bfloat16 and widen the result afterwards. This also rounds
the incoming gradient before each backward product, allowing the GPU
to use Bfloat16 tensor cores in both directions. The extra rounding
can change chunk boundaries and the loss curve. Compare both models
at the same precision.

Both choices keep the router, state-space recurrence, residual stream,
master weights and optimizer state in Float32. Either works with
`-fused-attention` on CUDA.

## How much work does chunking save?

The [Mamba-2 encoder](mamba2.ml) runs on every byte. The
[router](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/modules/dc.py)
compares adjacent encoded bytes. The first byte always starts a chunk.
The [causal Transformer](transformer.ml) runs on those boundary positions.
A causal moving average smooths the outputs, which are repeated up to
the next boundary. A Mamba-2 decoder processes the sum of these features and an
encoder residual. A straight-through estimator supplies gradients for
the discrete decisions. Use `-model transformer-outer` to replace both
outer stages with Transformers.

The default pads all rows to the full context. Use one of two options
to shorten the middle sequence during training.

- `-capacity 160` uses 160 slots if every row fits. Otherwise the whole
  batch uses the full context. At most two update shapes compile.
- `-bucket 128` rounds the longest row's chunk count up to a multiple
  of 128, capped at the context length. Extra shapes can improve
  throughput once compiled.

Both options run the encoder and router before the update. Only the
maximum chunk count is read back to choose a shape. The update reuses
the decisions and recomputes the encoder and probabilities for gradients.
No row is truncated or retried. Validation always uses the full context.

`bytes_per_chunk` measures actual compression. `allocated_fraction` counts
the slots including padding and `full_context_steps` counts updates at
full length. The extra encoder pass, synchronization and compilation
can outweigh the savings. `wall_s` includes setup and evaluation.
`train_s` includes sampling, planning, compilation, updates and metric
reads. `cached_bytes_per_s` excludes the first update at each new shape,
including its execution time. These are **bytes** per second. Token
counts from a model with a different vocabulary are not comparable.

The `large` profile follows the [released one-stage Large configuration](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/configs/hnet_1stage_L.json)
with four Mamba-2 layers on each side of 22 Transformer layers. It is
unsharded and needs over 10 GB for parameters, gradients and Adam
moments alone. The checks above use only the smaller profiles.
