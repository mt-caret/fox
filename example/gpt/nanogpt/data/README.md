# nanoGPT input data

`Nano_data.load_shakespeare ()` uses the same pinned Tiny Shakespeare
download as the [small GPT example](../../README.md). Like
[nanoGPT](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/data/shakespeare_char/prepare.py),
it sorts the 65 characters in the complete text, then splits after
1,003,854 tokens. The last 111,540 tokens supply validation windows.

`Nano_data.batch` samples start positions uniformly with replacement
within a split. Each window has one extra token for the final label.
Use a distinct step per microbatch, including during gradient accumulation.
Sampling is reproducible in Fox. PyTorch draws different windows.
The [shared token reader](../../../../lib/data/README.md) defines the
global row order, replica slicing and restart cursor. For sequential
batches only full global batches are available.

## OpenWebText

`Nano_data.load_tokens ~directory` memory-maps `train.bin` and `val.bin`
as little-endian uint16 arrays. Keep them unchanged during use. Each
sampled ID must fit the GPT-2 vocabulary (0 through 50,256). The model
pads the projection to 50,304 columns.

Point all comparison scripts at the original headerless files. The llm.c
runner prepends its own 1 KiB header to a separate copy. Using that copy
as raw input shifts the sampling window by 512 tokens and changes the
split lengths. Fox and the runner check for this header on load.

For the full training run, reuse the files from
[nanoGPT's OpenWebText preparation](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/data/openwebtext/prepare.py).
That recipe holds out 0.05% of documents with seed 2357, tokenizes with
GPT-2 BPE and appends end-of-text to each document. The resulting files
take about 18 GB, in addition to the dataset cache. Share the exact files
between Fox and PyTorch when comparing validation losses.

## Smaller throughput trial

This optional recipe uses one of the 80 shards of
[OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext/tree/79d93d786212f7344586290adb811d4ae6a1762c/plain_text).
It reserves 1,024 documents for validation and preserves document order
within each split. Its loss is **not comparable** to the full OpenWebText
result. Review the [dataset card and terms](https://huggingface.co/datasets/Skylion007/openwebtext/blob/79d93d786212f7344586290adb811d4ae6a1762c/README.md)
before use.

Run in an empty directory with `uv`, `curl` and `sha256sum`.

```sh
set -eu
base=https://huggingface.co/datasets/Skylion007/openwebtext/resolve
revision=79d93d786212f7344586290adb811d4ae6a1762c
curl -fsSL "$base/$revision/plain_text/train-00000-of-00080.parquet" -o first.parquet
echo 'caed9f4b7053d7cd4d1a13ce9ec9224d84a3bba1f11579193562a7e31ebe656e  first.parquet' | sha256sum -c -
uv run --python 3.12 --with numpy==2.6.0 --with pyarrow==27.0.0 --with tiktoken==0.14.0 python - <<'PY'
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken

out = Path("corpus")
out.mkdir()
source = pq.ParquetFile("first.parquet")
order = np.random.default_rng(2357).permutation(source.metadata.num_rows)
holdout = set(order[:1024])
enc = tiktoken.get_encoding("gpt2")
row = 0
with (out / "train.bin").open("wb") as train, (out / "val.bin").open("wb") as val:
    for block in source.iter_batches(batch_size=1024, columns=["text"]):
        for doc in enc.encode_ordinary_batch(block.column(0).to_pylist()):
            doc.append(enc.eot_token)
            np.asarray(doc, dtype="<u2").tofile(val if row in holdout else train)
            row += 1
PY
```

The resulting `corpus/` directory holds 111,993,191 training tokens
and 1,164,533 validation tokens.

## Train on a stream in order

`-tokens DIR` is an alias for `-openwebtext DIR`. It accepts the same pair
of headerless GPT-2 files, including other corpora with the same encoding.

Pass `-sequential` to take the first training window from token zero and
advance by exactly one context per row across devices, microbatches
and updates. A window's last target is the next window's first input.
The trainer checks that both files are long enough before allocating
the model. It never wraps to the start of the training stream.

Every evaluation uses the same prefix of each split. With context
1,024, `-batch-size 32 -eval-iters 320` scores 10,485,760 next-token targets
from each file. Each split needs at least one more token for the last label.
Grouping evaluation batches keeps the same positions. The model starts
a fresh context at each row, even if a document continues into it.

Use the same data, order, batch size and accumulation when resuming. The
checkpoint stores the completed step, and the trainer calculates the file
offset from that step and the current batch settings.

## Use the nanoGPT speedrun's FineWeb data

`-fineweb-shards N` fetches the validation file and the first N training
files from [the pinned token release](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/889765ea1f903759787add96995d81171b632d0c).
Each contains 100 million GPT-2 token IDs (about 200 MB), except for
the shorter final training shard. N ranges from 1 to 103. The cache lives
at `$XDG_CACHE_HOME/fox` or `~/.cache/fox`. Cached files are checked
against their SHA-256 digests. The trainer maps the payloads directly,
so no second copy of the corpus is needed. The download is opt-in.

To cache the files before starting a timed run, use the same number of
training shards as the trainer. This example fetches the validation
shard and two training shards, about 600 MB in total.

```sh
dune exec example/datasets/cache_fineweb.exe -- -shards 2
```

The command prints each verified path. Pass `-shards 0` to fetch only
the validation shard. The trainer checks the files again on startup.

For a short GPU check after following the [setup](../README.md), run

```sh
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  _build/default/example/gpt/nanogpt/run/train.exe \
  -cuda -fineweb-shards 1 -sequential -batch-size 8 \
  -gradient-accumulation-steps 4 -steps 20 -eval-iters 8 \
  -fused-attention -fused-layer-norm -online-loss
```

This scores a small prefix. Set `-eval-iters 1280` at that batch size to
score [the full 10,485,760 validation targets](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/config.py#L21).
Keep `-sequential` to fix the positions across runs. Omitting it uses the
ordinary nanoGPT random windows. The speedrun uses different context
boundaries, training stages and model architecture. Its record time also
excludes compilation and warmup. Report these choices with results.
