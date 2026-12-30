# DeepSeekMoE in Fox

This example implements the decoder in [DeepSeekMoE 16B Base](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base).
It trains from scratch. The small preset keeps the routing pattern while
reducing the number of layers, sequence length and matrix sizes.

| | Tiny Shakespeare preset | [16B Base config](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/config.json) |
|---|---:|---:|
| Vocabulary | 65 | 102,400 |
| Context | 32 | 4,096 |
| Width | 64 | 2,048 |
| Attention heads | 4 | 16 |
| Dense layers + MoE layers | 1 + 2 | 1 + 27 |
| First feed-forward width | 352 | 10,944 |
| Expert width | 48 | 1,408 |
| Shared + routed experts per token | 2 + 6 of 64 | 2 + 6 of 64 |
| Total parameters | 1,350,208 | 16,375,728,128 |
| Active parameters per token | 281,152 | 2,828,650,496 |

The counts include the separate input embeddings and output projection.
`Model.Config.deepseek_moe_16b` describes the full dimensions for inspection.
Its Float32 parameters alone need 61 GiB. The example does not load the
published weights, tokenizer or training corpus.

## Architecture

Each residual block uses pre-RMSNorm, bias-free multi-head causal attention
with split-half rotary embeddings and a SwiGLU feed-forward network. Only
the first block uses a fully dense feed-forward network.

The remaining blocks follow the [reference implementation](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/modeling_deepseek.py).
Both shared experts run on every token. Their intermediate activations
are concatenated so their summed output needs only one down projection.
The router uses a softmax over all 64 experts and keeps the six highest
probabilities **without renormalizing**. Each token receives the sum of
the shared path and its six weighted routed outputs.

The training objective adds 0.001 times the auxiliary loss from each sparse
layer to mean next-token cross-entropy. For each sequence, multiply each
expert's mean router probability by its fraction of assignments, sum and
multiply by the number of experts. Average over the batch. This follows
the [per-sequence setting](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/configuration_deepseek.py)
and the balance coefficient in [section 5.1 of the paper](https://arxiv.org/pdf/2401.06066#page=15).
The reference configuration uses the paper's 0.006 initialization standard
deviation for matrices. The tiny preset uses 0.02. RMSNorm gains start at one.

## Checking the implementation

Run `dune build @example/deepseek_moe/runtest`. With the optional Torch
bindings installed, the tests compare a small three-layer decoder against
a separate libtorch implementation that evaluates all experts. They check
logits, the balance term, the training loss and every parameter gradient.
