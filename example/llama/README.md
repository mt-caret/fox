# Cached Llama inference

This example runs a small, untied Float32 Llama model with grouped-query
attention, split-half rotary embeddings and a SwiGLU feed-forward layer.
It consumes and returns **token IDs**. Use the checkpoint’s tokenizer for
text and include any beginning-of-sequence ID in the prompt.

## Try an open checkpoint

From the repository root, fetch the configuration and weights for
[shibatch/tinygpt1m](https://huggingface.co/shibatch/tinygpt1m/tree/35183741eec9273e191b1f3b333c6ce3655e4b58/hf).
This checkpoint has two blocks, nine query heads, three KV heads and a
128-position context. Its beginning-of-sequence ID is 2001.

```bash
revision=35183741eec9273e191b1f3b333c6ce3655e4b58
checkpoint=$(mktemp -d)
(
  set -eu
  cd "$checkpoint"
  for file in config.json model.safetensors; do
    curl -fLsS "https://huggingface.co/shibatch/tinygpt1m/resolve/$revision/hf/$file" -o "$file"
  done
  sha256sum -c <<'SHA256'
2f423ba56ac3bf99072278e1f37ed43b29b6d5aced3fbd8b65d64ea26e96dee4  config.json
11351a8cdf2089ac3af28b425b3dc1ec1f00f0936b9084b8657f45afff351381  model.safetensors
SHA256
) &&
opam exec -- dune exec example/llama/generate.exe -- "$checkpoint" -prompt 2001 -generate 8
```

The CPU command returned `424,440,258,392,11,396,279,258`.
Use `-prompt 2001,10,17` for a longer prefix. Generation greedily returns
exactly the requested number of IDs, even across an EOS. The last ID is
a prediction, so a prompt with `P` tokens and `N` new tokens requires
`P + N - 1` positions. Longer requests fail before dispatch. Add `-cuda`
to use a configured CUDA client.

## What runs

[Model](model.ml) checks the Hugging Face names, dimensions and dtypes.
The example supports one local, unsharded `model.safetensors` with
Float32 weights, untied embeddings, bias-free projections, standard RoPE,
RMSNorm and SiLU gating. It keeps each projection in its stored
`[outputs; inputs]` layout and transposes it inside the Fox computation.
No remote model code is loaded.

[Decoder](decoder.ml) uploads the weights once per generation. A full
causal pass over the prompt fills one `Fox_nn.Kv_cache` per layer. Each
subsequent step rotates only the new query and key at the current runtime
position, appends one KV pair per head, and attends through that position.
The cache keeps its fixed shape and step calls donate its old buffers.
An index error after dispatch can consume the donated cache. Index checks
may synchronize to read a scalar validity flag. Generation also reads
one greedy ID per token. It keeps the logits and cache on the device.

## Check all positions

`opam exec -- dune build @example/llama/runtest` uses a deterministic
local fixture. After fetching the pinned model, optionally compare every
logit of the full pass and of sequential decoding with an independent
CPU PyTorch calculation using explicit KV repetition. This uses a Python
environment with PyTorch and requires no further network access. Run it
in the same shell with the checkpoint directory from above.

```bash
opam exec -- dune build example/llama/generate.exe
python3 example/llama/compare.py _build/default/example/llama/generate.exe "$checkpoint"
```

The diagnostic `-scores` mode transfers all logits to the host. The check
also compares the eight greedy predictions from a five-token prompt.

On CPU, all 256,256 logits at the 128 positions agreed with the
PyTorch reference within an absolute tolerance of 0.0001. The largest
absolute differences in one run were 0.00001264 for the full pass and
0.00001026 for cached decoding. All eight greedy IDs matched.
