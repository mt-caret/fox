# Benchmark nanoGPT

The [three-way comparison](compare.md) measures full GPT-2 updates
in Fox, compiled nanoGPT and llm.c on the same B300. It also isolates
the effects of Bfloat16 residuals and the tanh GELU approximation.

The [B300 comparison](throughput.md) covers both training presets,
the individual optimizations and the original compiled PyTorch model.
The [llm.c comparison](llmc.md) times 124M GPT-2 training against
the CUDA implementation at four microbatch sizes.
The [batching experiments](batches/README.md) separate the cost of
evaluation, gradient accumulation and startup in three trainers.
The [GPU scaling results](scaling.md) compare both trainers on one, two
and four devices, holding the number of tokens per update fixed.
The [four-GPU dispatch comparison](dispatch.md) varies how many GPUs each
process drives and where gradient accumulation runs.
The [FineWeb decoder profile](decoder-profile/README.md) breaks down B300
training time across attention, matrix products and the classifier.

The [nanoGPT Shakespeare example](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291#quick-start)
reports a best validation loss of 1.4697 in about three minutes on one A100.
Use the same GPU for both runs to compare Fox with the upstream implementation.

See [the earlier B300 and RTX 4090 runs](results.md) for every validation curve,
including runs that missed the target. Run the [Fox trainer](../../example/gpt/nanogpt/README.md)
on the same GPU before or after the reference.

## Run the reference

Use CPython 3.12 or newer with its development headers, a CUDA build of
PyTorch, NumPy and requests.
The runner checks the upstream source files and the Tiny Shakespeare checksum,
then runs the original preparation script and training loop in a temporary
directory. The command below reads the Tiny Shakespeare file cached by Fox.
If you run nanoGPT first, use `--data /path/to/input.txt` with the
[pinned corpus](throughput.md#reproduce).

```sh
work=$(mktemp -d)
git clone https://github.com/karpathy/nanoGPT.git "$work/nanoGPT"
git -C "$work/nanoGPT" checkout 3adf61e154c3fe3fca428ad6bc3818b27a3b8291
unset NVIDIA_TF32_OVERRIDE
export CUDA_VISIBLE_DEVICES=0
export TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export TRITON_CACHE_DIR="$work/triton"
python -u benchmarks/nanogpt/reference.py "$work/nanoGPT" --output "$work/run"
```

For a quick check, append `--steps 4 --eval-interval 2 --eval-iters 2`.
The runner requires a new output directory. Use fresh compiler caches for
both frameworks when comparing first runs.

The default [recipe](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py)
uses 64 windows of 256 characters per update, Bfloat16 autocast and
`torch.compile` on the model. Each evaluation averages 200 batches on each
of the training and validation splits, starting at step zero and continuing
every 250 updates through step 5,000. nanoGPT takes one more optimizer step
after its last evaluation. The curve ends when that evaluation finishes.

## Run the 124M OpenWebText reference

Pass the directory containing the same little-endian uint16 `train.bin`
and `val.bin` files used by Fox. The runner links only these two files
into a temporary checkout. Use the checkout, environment and fresh caches
from the command above. This short run uses the full effective batch.

```sh
python -u benchmarks/nanogpt/reference.py "$work/nanoGPT" \
  --openwebtext /path/to/corpus --output "$work/gpt2" \
  --steps 60 --eval-interval 20 --eval-iters 3 --log-interval 2
```

The [upstream GPT-2 recipe](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_gpt2.py)
uses a 1,024-token context, a padded 50,304-token vocabulary and zero dropout.
On one GPU the runner accumulates 40 microbatches of 12 sequences before
clipping gradients and applying AdamW. This gives the same 491,520 training
tokens per update as eight GPUs doing five microbatches each. For less
device memory, keep `--batch-size` times `--gradient-accumulation-steps` at
480, for example `--batch-size 4 --gradient-accumulation-steps 120`.
Changing the microbatch size also changes the number of tokens per
evaluation batch.

The defaults are 600,000 updates and 200 evaluation batches per split
every 1,000 updates. Shortening the run leaves the 2,000-update warmup
and 600,000-update schedule intact. Pick a multiple of the evaluation
interval and include at least two intervals to measure steady throughput.
Training uses `torch.compile` with Bfloat16 autocast and no W&B logging.
OpenWebText checkpoints overwrite `ckpt.pt` after every evaluation
except step zero. Allow about 1.5 GB for that file.

## Isolate attention and optimizer costs

Use the following short runs to compare steady training rates with
`torch.compile` enabled throughout. Keep batch size, dropout, compilation
mode and the measurement schedule the same. Compare multiple trials in
alternating order.

```sh
for operation in stock sdpa fused-adamw; do
  set --
  if [ "$operation" != stock ]; then set -- --ablate "$operation"; fi
  python -u benchmarks/nanogpt/reference.py "$work/nanoGPT" \
    --output "$work/$operation" --steps 1250 --eval-interval 250 --eval-iters 3 "$@"
done
```

`--ablate sdpa` selects nanoGPT’s explicit masked attention branch.
`--ablate fused-adamw` lets PyTorch choose its regular AdamW implementation.
Pass both flags to select both fallbacks. The runner enables these branches
only in a temporary copy after checking the pinned sources. It records the
changes under `ablations` in `summary.json`. The standard Shakespeare
summary rejects these diagnostic runs. Different attention implementations
can draw different dropout masks, so use these runs to measure speed.

## Read the results

Pass a Fox log, a reference output directory or both to the summary script.
For example, redirect the Fox GPT-2 trainer’s output to `"$work/fox-gpt2.log"`
and compare it with the reference above.

```sh
python benchmarks/nanogpt/summarize.py "$work/fox-gpt2.log" "$work/gpt2"
```

Match the preset, precision, tokens per update and evaluation schedule.
Use the same input files in both trainers. For a median, group repeated
runs with the same batch size, implementation, logging interval and compiler
flags. Logging can force a device wait. The script cannot detect changes to
the compiler environment, such as `XLA_FLAGS`.

Throughput counts training tokens per second from the first evaluation
after step zero to the last, excluding evaluation time. Only the full
Shakespeare run reports time to 1.4697.

- `curve.csv` records unrounded losses. At each evaluation, `wall_seconds`
  includes data preparation, setup, compilation, training, evaluation and
  all earlier checkpoint writes. The runner starts timing before data
  preparation using an already downloaded corpus. `train_seconds` counts
  only training intervals and includes first-update compilation.
- `summary.json` records the best validation row, the first measured row at
  or below 1.4697 for Shakespeare (null for no hit), first evaluation and
  update times, GPU, software versions and training config.
  `steady_train_tokens_per_second` drops the first training interval.
  `peak_bytes` is the peak live tensor memory PyTorch reports through each
  evaluation.
- For OpenWebText, `corpus_tokens` records both split lengths and the
  runner omits the Shakespeare loss threshold. Keep the corpus revision
  and split alongside each result, especially for a subset of OpenWebText.
- For Shakespeare, upstream writes `ckpt.pt` when validation improves
  after step zero.

The timer uses CPython line events on the top-level training loop, with
CUDA synchronization at evaluation boundaries and after the first update.
The source hash pins those line numbers. Random initialization, minibatch
sampling, dropout and GPU kernels can differ across runs, so compare the
curves and report the first measured hit without interpolating.
