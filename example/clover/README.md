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

Each replica samples contiguous windows with replacement. The sampler follows
[the reference data loader](https://github.com/IST-DASLab/CloverLM/blob/806f17598423b8a34a692578b324a691cb5c8c94/src/data/utils_data.py)
with seed `654356 + replica * 2097593`. Tests check window starts against
PyTorch 2.7.1's CPU `torch.randint` for both short and large streams.

The reference batch comprises 512 sequences of 1,024 predictions. Eight
replicas each process two microbatches of 32 sequences before each update.
The `590000` updates total 309,329,920,000 predicted tokens. The learning rate
rises from 0.000003 to 0.003 over 2,000 updates, stays level, then falls
linearly over the last 20,000 updates.
