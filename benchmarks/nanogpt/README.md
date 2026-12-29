# Time to the nanoGPT validation loss

The [nanoGPT Shakespeare example](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291#quick-start)
reports a best validation loss of 1.4697 in about three minutes on one A100.
Use the same GPU for both runs to compare Fox with the upstream implementation.

See [the B300 and RTX 4090 runs](results.md) for every validation curve,
including runs that missed the target. Run the [Fox trainer](../../example/gpt/nanogpt/README.md)
on the same GPU before or after the reference.

## Run the reference

Use CPython 3.12 or newer with its development headers, a CUDA build of
PyTorch, NumPy and requests.
The runner checks the upstream source files and the Tiny Shakespeare checksum,
then runs the original preparation script and training loop in a temporary
directory. It reads the cached Fox corpus or accepts `--data PATH`.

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

## Read the results

- `curve.csv` records unrounded losses. At each evaluation, `wall_seconds`
  includes data preparation, setup, compilation, training, evaluation and
  all earlier checkpoint writes. The runner starts timing before data
  preparation using an already downloaded corpus. `train_seconds` counts
  only training intervals and includes first-update compilation.
- `summary.json` records the best validation row, the first measured row at
  or below 1.4697 (null for no hit), first evaluation and update times, GPU,
  software versions and training config. `steady_train_tokens_per_second`
  drops the first training interval. `peak_bytes` is the peak live tensor
  memory PyTorch reports through each evaluation.
- Upstream writes `ckpt.pt` when validation improves after step zero.

The timer uses CPython line events on the top-level training loop, with
CUDA synchronization at evaluation boundaries and after the first update.
The source hash pins those line numbers. Random initialization, minibatch
sampling, dropout and GPU kernels can differ across runs, so compare the
curves and report the first measured hit without interpolating.
