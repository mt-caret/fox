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
