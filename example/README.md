# Training examples

Run these commands from the repository root after [building Fox](../README.md#building).

```bash
opam exec -- dune exec example/fox_examples.exe -- nanogpt -train
opam exec -- dune exec example/fox_examples.exe -- whisper -train
opam exec -- dune exec example/fox_examples.exe -- vit -train
opam exec -- dune exec example/fox_examples.exe -- gcn -train
```

Add `-cuda` for a GPU or `-steps 10` to try a shorter run. Each command starts
from seeded weights. The [training loop](run_training.ml) differentiates the
cross-entropy loss with respect to every trainable parameter. One JIT call
computes the gradients and Adam update. Float32 weights and both moment
estimates stay on the device and are donated to the next step.

The [dataset library](datasets) uses `curl`, `sha256sum`, `gzip` and `tar`.
It downloads only the selected data, verifies SHA-256 digests and reuses
the files under `$XDG_CACHE_HOME/fox` (by default `~/.cache/fox`).

The [CloverLM trainer](clover/README.md) supports an offline check, a
ClimbMix text sample and the full 29-layer architecture. It can split
each update across microbatches, GPUs and workers.

## What to expect

The table shows one CPU run with the default settings. Loss is mean
cross-entropy in nats on the same held-out examples before and after
training. The final output also reports scores on the first training batch.
Results can vary across devices.

| Model | Updates | Held-out loss | Final accuracy |
| --- | ---: | ---: | ---: |
| [nanoGPT](models/nanogpt.ml) | 500 | 4.38 → 2.28 | 33.6% |
| [Whisper](models/whisper.ml) | 300 | 2.82 → 0.11 | 96.0% |
| [ViT](models/vit.ml) | 500 | 2.65 → 0.25 | 92.5% |
| [GCN](models/gcn.ml) | 50 | 1.95 → 0.79 | 75.8% |

- **nanoGPT** predicts the next character in [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
  It samples 32-character windows from the first 90% of the text and scores
  4,096 next-character predictions in the final 10%.
- **Whisper** recognizes one digit per clip in the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset).
  A small encoder and causal decoder use spectral features and a two-token
  prompt. The split holds out recordings 0–4 for every speaker and digit,
  leaving 2,700 training clips and 300 test clips. Both sets contain the same
  six speakers.
- **ViT** classifies [MNIST](https://www.tensorflow.org/datasets/catalog/mnist)
  images using sixteen 7×7 patches. One epoch covers all 60,000 training
  images. Evaluation uses the 10,000 test images.
- **GCN** predicts paper topics on the [Cora citation graph](https://github.com/tkipf/pygcn/tree/master/data/cora).
  Message passing uses the full graph. A seeded split exposes 20 labels per
  topic during training and reserves the other 2,568 labels for evaluation.

## Offline checks

Omit `-train` to compare logits with a PyTorch reference and check input
gradients using eager Fox, Torch, XLA and finite differences. Use
`-check-training` for a small synthetic task. The check requires held-out
loss to drop by more than half and accuracy to reach at least 75%.
Both checks run under `dune runtest` and `dune build @runtest-gpu`.

## DeepSeekMoE

Run `opam exec -- dune exec example/deepseek_moe/train.exe -- -check` for
an offline CPU training check. The [DeepSeekMoE guide](deepseek_moe/README.md)
also covers training on Tiny Shakespeare, comparing routed and dense
models and measuring held-out loss on the full 28-layer network.

## MNIST with SGD

The [fully connected classifier](mnist.ml) uses float64 and SGD. Run
`opam exec -- dune exec example/fox_examples.exe -- mnist -download` to
train for one epoch on the same cached MNIST files as ViT. Omit `-download`
to use the four uncompressed IDX files in `mnist/`, or pass `-check` to compare
three compiled updates against host updates on synthetic data.

## Byte language models

[Train H-Net](hnet/README.md) to learn chunk boundaries directly from bytes.
Compare it with a similarly sized byte Transformer on the same held-out
targets and measure how much time padding and compilation cost.

## Inference from a Hugging Face checkpoint

The [Llama example](llama/README.md) loads named SafeTensors weights, fills
a grouped-query KV cache with a prompt and generates more token IDs.
Its optional CPU reference checks every logit through the full context.
