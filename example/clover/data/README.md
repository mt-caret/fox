# ClimbMix for CloverLM

Run the commands from the Fox root with Python 3.11 or newer. Choose a new
output directory outside the checkout. Both commands write `train.bin` and
`val.bin` as flat, little-endian uint16 IDs with no header. Pass the output
directory to the trainer with `-data`. The OCaml build needs neither Python
nor a dataset.

## Convert the authors' training streams

For the published split and token order use `train_X.pt` and `val_X.pt`
from [CloverLM](https://github.com/IST-DASLab/CloverLM/tree/806f17598423b8a34a692578b324a691cb5c8c94#readme).
The authors link to about 610 GB of pretokenized data. Allow space for
another copy of the two streams. Conversion is offline.

```sh
python3 -m pip install numpy==2.2.6 torch==2.7.1
python3 example/clover/data/prepare.py convert /data/climbmix /data/clover
```

The converter memory maps the CPU tensors and checks the type, rank and
vocabulary range in chunks. It keeps every ID, including the end-of-text
tokens the authors inserted between documents. It only publishes the
output directory when both streams are ready.

## Run a smaller experiment on real text

The sample command downloads one 295 MB Parquet shard of
[ClimbMix10M](https://huggingface.co/datasets/gvlassis/ClimbMix10M), the
[32,000-token vocabulary](https://huggingface.co/gvlassis/tokenmonster) and
the [TokenMonster executable](https://huggingface.co/alasdairforsythe/tokenmonster)
for x86-64 Linux. It checks all three SHA-256 digests before running the
tokenizer. Use a private cache directory.

```sh
python3 -m pip install numpy==2.2.6 pyarrow==20.0.0 tokenmonster==1.1.12
python3 example/clover/data/prepare.py sample /tmp/clover-data \
  --cache "$HOME/.cache/fox/climbmix"
```

Following the [reference encoder](https://github.com/IST-DASLab/CloverLM/blob/806f17598423b8a34a692578b324a691cb5c8c94/src/data/utils_data.py),
encode each document independently and append ID 14199. Use the first 65,536
documents for training (39,703,215 IDs) and the next 4,096 for validation
(2,360,439 IDs). This contiguous subset is useful for checking training
and measuring throughput. Its validation losses are specific to this split.
