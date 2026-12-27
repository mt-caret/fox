# Train a 10.7M-parameter GPT

This six-layer decoder predicts the next character in Tiny Shakespeare.
It uses six attention heads, width 384, a 64-character context, learned
positions and a shared input and output embedding. Each pre-normalized
block has causal self-attention and a GELU feed-forward network. Dropout
on the input embeddings uses a fresh mask for each step.

[Build Fox](../../README.md#building), then run from the repository root.
The first run downloads and verifies the dataset. Omit `-cuda` for CPU.

```sh
opam exec -- dune exec --profile release example/gpt/train.exe -- \
  -cuda -steps 1000 -checkpoint gpt.bin -generate 128
```

The first 90% of the text supplies training windows. Validation uses 4,096
predictions in the final 10%. Each step trains on eight windows with
global gradient clipping at 1, AdamW and cosine decay after warmup.
The learning rate, bias corrections, labels, token IDs and dropout mask
are inputs to a single compiled update. It donates the old weights and
both optimizer moments.

Use `-precision highest` to request full float32 matrix products throughout
training, evaluation and generation. Ordinary runs use XLA's default choice.
Benchmark runs use `highest` unless overridden. Both accept `default`, `high`
and `highest`. Use the same setting when resuming a run.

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

One RTX 4090 run went from 4.179 to 1.980 held-out cross-entropy in nats
and from 1.83% to 41.21% accuracy. A second run restored at step 500
finished with the same accuracy and a loss within 0.000007 of the first.
Floating-point GPU results can differ across executions.

See [the benchmark](../../benchmarks/gpt/README.md) to compare blocking
training updates against JAX and PyTorch.
