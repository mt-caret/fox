# Train a 10.7M-parameter GPT

This six-layer decoder predicts the next character in Tiny Shakespeare.
It uses six attention heads, width 384, a 64-character context, learned
positions and a shared input and output embedding. Each pre-normalized
block has causal self-attention and a GELU feed-forward network. Dropout
on the input embeddings uses a fresh mask for each step.

[Build Fox](../../README.md#building), then run from the repository root.
The first run downloads and verifies the dataset. Omit `-cuda` for CPU.
Pass `-data FILE` to train on a local text file without downloading anything.
The model treats each byte as a token. Both splits need at least 65 bytes
and all validation and prompt bytes must occur in the training split.

```sh
opam exec -- dune exec --profile release example/gpt/train.exe -- \
  -cuda -steps 1000 -checkpoint gpt.bin -generate 128
```

The first 90% of the text supplies training windows. Validation uses 4,096
predictions in the final 10%. Each step trains on eight windows with
global gradient clipping at 1, AdamW and cosine decay after warmup.
Each row contains 65 consecutive tokens. The compiled step uses the first
64 as inputs and the last 64 as next-token labels. The learning rate
and Adam bias corrections stay on the host, so the update uses
`Fox.jit ~pack_scalars:true` to upload all three together. The step also
takes a scalar dropout key and donates the old weights and both optimizer moments.

The update expands that Int64 key into a mask on the device.

Use `-precision highest` to request full precision for Float32 products in
training, evaluation and generation. Ordinary runs use XLA's default choice.
Benchmark runs use `highest` unless overridden. Both accept `default`, `high`
and `highest`.

Add `-bf16` for mixed precision. Each block rounds the inputs, weights
and outputs of its four linear projections to Bfloat16. The attention
products, residual stream, tied output projection and optimizer state
stay in Float32. Use the same `-precision` and `-bf16` settings for a
resumed run. The checkpoint stores Float32 weights in either mode.

Use `-pipeline` to submit the next update before waiting for the previous
loss. The loop keeps at most two updates in flight, drains them before
evaluation or a checkpoint, and leaves index checks enabled. The default
waits for each step to finish before starting the next one.

## Resume a run

Set `-steps` to the **total** schedule length on both commands. The saved
step and seed determine the next batch and dropout mask. The checkpoint
also includes all parameters and both optimizer moments. Keep the same
dataset, model and schedule when resuming.

```sh
opam exec -- dune exec --profile release example/gpt/train.exe -- \
  -cuda -steps 1000 -stop-after 500 -checkpoint halfway.bin
opam exec -- dune exec --profile release example/gpt/train.exe -- \
  -cuda -steps 1000 -resume halfway.bin -checkpoint gpt.bin -generate 128
```

Use `-resume gpt.bin -steps 1000 -generate 128` on the finished checkpoint
to sample without more updates. `-prompt` accepts characters from the
training alphabet. Generation uses a fixed context and temperature 0.8.

One RTX 4090 run with host dropout went from 4.179 to 1.980 held-out
cross-entropy in nats and from 1.83% to 41.24% accuracy. A second run restored at step 500
finished with the same accuracy and a loss within 0.000026 of the first.
Floating-point GPU results can differ across executions.

See [the benchmark](../../benchmarks/gpt/README.md) to compare blocking
and pipelined training against JAX and PyTorch.

For the 64 × 256 character-level training recipe and validation target, see
[the nanoGPT reproduction](nanogpt/README.md).
