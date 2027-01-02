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

Each stack stores corresponding parameters together in layer order.
The optimizer updates one tensor per named field. Concatenating at the
first axis preserves the distinction between weight matrices and
vectors, so gains and biases still have no weight decay.

## Compare with a byte Transformer

See the [three-seed B300 comparison](results/README.md) for the validation
curves and timing of all four configurations.

Use the same file, seed, split, batch and context for every model.
The example below uses the first 32,768 documents from the pinned
[ClimbMix10M shard](https://huggingface.co/datasets/gvlassis/ClimbMix10M/blob/4973e91b605ed0ba184b309b69f3952ebb391036/data/train-00000-of-00060.parquet).
It trains on 29,696 documents and reserves the final 3,072.

<details>
<summary>Prepare the raw UTF-8 data with curl, sha256sum and uv</summary>

Run in a directory without an existing `bytes.txt`. The command keeps
the original document order and appends two line feeds per document.

```bash
(
  set -e
  revision=4973e91b605ed0ba184b309b69f3952ebb391036
  url="https://huggingface.co/datasets/gvlassis/ClimbMix10M/resolve/$revision"
  test -f sample.parquet || curl --fail --location \
    "$url/data/train-00000-of-00060.parquet" --output sample.parquet
  echo 'cecc3dc31f8125ad4c956695c91dd960f75c9400ee1f94bead8123df2344f89c  sample.parquet' | sha256sum --check -
  uv run --no-project --python 3.12 --with pyarrow==20.0.0 python - <<'PY'
from itertools import islice
import pyarrow.parquet as pq

batches = pq.ParquetFile("sample.parquet").iter_batches(512, columns=["text"])
with open("bytes.txt", "xb") as out:
    for i, batch in enumerate(islice(batches, 64)):
        if i == 58:
            print("-split-byte", out.tell())
        for text in batch.column(0).to_pylist():
            out.write(text.encode("utf-8") + b"\n\n")
PY
  echo 'e7db18be817c097d6aed156b7a1090cfbf4c090ffe862f36d35ef34bcf0703ea  bytes.txt' | sha256sum --check -
)
```

</details>

From the repository root, adjust the path to `bytes.txt` as needed.
This trains a 19.69M parameter H-Net for 32,768,000 byte predictions.

```bash
opam exec -- dune exec example/hnet/train.exe -- \
  -cuda -bf16 -fused-attention -profile medium \
  -data bytes.txt -split-byte 88327025 \
  -context 512 -batch 16 -steps 4000 -eval-batches 8 \
  -learning-rate 0.0006 -seed 1337 -capacity 160
```

Use `-outer-layers` and `-outer-width` to vary the encoder and decoder
together. The inner Transformer takes `-layers` and `-inner-width`.
Its head depth stays fixed at the profile default (64 for medium).
For example, `-outer-layers 1 -outer-width 192 -layers 8 -inner-width 512`
uses one Mamba-2 layer per side around eight Transformer layers.

For a flat Transformer, replace `-capacity 160` with one of the following.

| Arguments | Layers | Width | Heads | Parameters | Match |
| --- | ---: | ---: | ---: | ---: | --- |
| `-model flat -layers 11` | 11 | 384 | 6 | 19.67M | Parameter count |
| `-model flat-narrow` | 10 | 256 | 4 | 8.04M | Approximate matrix arithmetic |

All three models predict the same 256 classes. `-split-byte N` puts
the first N bytes into training and reserves the rest for validation.
For concatenated files, set N to the training file's size in bytes.
Omitting the flag splits at 90% of the file, which can divide a document.
Training samples windows with replacement. Validation uses fixed,
evenly spaced windows with disjoint targets. Neither crosses the split.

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

To also test mixed precision in the [Mamba-2 state-space scan](ssd.ml),
use `-bf16-products -bf16-ssd` on H-Net. This uses Bfloat16 operands
within each block. Scores, accumulated writes, decay factors and the
recurrence between blocks stay in Float32. Local outputs and the
projection of the incoming state round to Bfloat16 before addition.
This changes both forward and backward rounding.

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
including its execution time. The device accumulates loss and boundary
counts across all updates. Only logged samples and the final totals
are copied back. A nonfinite value between logs can therefore surface
at the summary. Use `-log-every 1` to check each step immediately.

These are **bytes** per second. Token
counts from a model with a different vocabulary are not comparable.

The `large` profile follows the [released one-stage Large configuration](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/configs/hnet_1stage_L.json)
with four Mamba-2 layers on each side of 22 Transformer layers. It is
unsharded and needs over 10 GB for parameters, gradients and Adam
moments alone. The checks above use only the smaller profiles.
