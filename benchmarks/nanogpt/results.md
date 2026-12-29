# Time to validation loss on Tiny Shakespeare

These measurements predate the fused CUDA kernels. See the [follow-up on one B300](throughput.md) for current numbers.

The target is [nanoGPT’s reported 1.4697](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291#quick-start)
nats per character. We count the first measured validation at or below the
threshold, with no interpolation. The [full curves](shakespeare.csv) include
every evaluation, even for runs that missed.

## Comparison

| GPU | Implementation | Hits | Best loss | To step 1,750 | To step 5,000 | Training tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B300 | Fox · Triton GEMM off | 2/3 | 1.46475 | 43.3 s | 88.2 s | 1,788,195 |
| B300 | Fox · default | 1/3 | 1.47337 | 54.7 s | 93.1 s | 2,015,986 |
| B300 | nanoGPT | 2/3 | 1.46722 | 58.7 s | 92.5 s | 2,701,867 |
| 4090 | Fox · default | 1/1 | 1.46728 | 60.5 s | 138.1 s | 991,737 |
| 4090 | nanoGPT | 0/1 | 1.47091 | 62.1 s | 136.7 s | 1,188,052 |

The B300 columns give medians over three independent processes with the
same seed. The RTX 4090 rows are single runs. Time to step 1,750 includes
the validation at that step. Training throughput measures updates 251
through 5,000, excluding evaluation and checkpointing.

The short run rewards fast compilation. Disabling Triton GEMMs in Fox
reduced the time to the initial evaluation and first update on the B300.
The upstream training loop processed more tokens per second once compiled.
The hardware and shapes matter, so Fox keeps the default XLA setting.

## Every trial

| GPU | Implementation | Trial | First step at target | Elapsed at target | Best loss | Through initial evaluation | First update |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B300 | Fox · Triton GEMM off | 1 | 1250 | 35.75 s | 1.461412 | 9.6 s | 7.3 s |
| B300 | Fox · Triton GEMM off | 2 | 1750 | 40.91 s | 1.464746 | 9.2 s | 6.4 s |
| B300 | Fox · Triton GEMM off | 3 | — | — | 1.470460 | 10.3 s | 7.4 s |
| B300 | Fox · default | 1 | — | — | 1.476288 | 17.2 s | 14.6 s |
| B300 | Fox · default | 2 | — | — | 1.473371 | 17.0 s | 14.8 s |
| B300 | Fox · default | 3 | 1750 | 54.75 s | 1.463303 | 17.1 s | 14.8 s |
| B300 | nanoGPT | 1 | 1750 | 60.35 s | 1.462307 | 15.4 s | 24.8 s |
| B300 | nanoGPT | 2 | — | — | 1.471134 | 15.2 s | 23.8 s |
| B300 | nanoGPT | 3 | 1750 | 58.75 s | 1.467224 | 14.9 s | 24.3 s |
| 4090 | Fox · default | 1 | 1500 | 54.13 s | 1.467282 | 7.2 s | 9.0 s |
| 4090 | nanoGPT | 1 | — | — | 1.470906 | 11.3 s | 9.5 s |

The initial evaluation includes startup, corpus preparation from cached text,
initialization, compilation of evaluation and 200 batches per split. The first
optimizer update includes training compilation. The dash marks a miss.
Near the minimum, variation between runs can move the loss across the target.
The sample is too small to infer a reliable hit probability. All models
overfit later in training. Compare validation at the best checkpoint.

## Reproduce

Run [the pinned reference](README.md) and the [Fox training example](../../example/gpt/nanogpt/README.md)
in separate processes on an otherwise idle GPU. The upstream runner invokes
the original compiled model with fused AdamW. Its outer training loop and
evaluation schedule are unchanged. The final validation is at update 5,000,
before the extra update in the upstream loop. Use a fresh output directory
and fresh compiler caches for each trial. Both training commands write
checkpoints on improvement.

```sh
opam exec -- dune build --profile release example/gpt/nanogpt/run/train.exe
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
unset NVIDIA_TF32_OVERRIDE XLA_FLAGS
bin=_build/default/example/gpt/nanogpt/run/train.exe
CUDA_CACHE_PATH="$work/cache" opam exec -- "$bin" -cuda -checkpoint "$work/best.fox" > "$work/fox.log"
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false CUDA_CACHE_PATH="$work/cache2" \
  opam exec -- "$bin" -cuda -checkpoint "$work/alternate.fox" > "$work/alternate.log"
python benchmarks/nanogpt/summarize.py "$work/fox.log"
python benchmarks/nanogpt/summarize.py "$work/alternate.log"
```

Pass several logs from the same configuration to summarize.py for a median.
Pass the reference output directory in place of a Fox log. In both cases
the script checks for a complete set of 21 evaluations.

### Environment

- One NVIDIA B300 SXM6 AC, driver 610.57.04, with one benchmark process at
  a time. The secondary runs used a shared RTX 4090 host.
- [Fox d3e9adc](https://github.com/mt-caret/fox/tree/d3e9adc142c0c6c453bf08e8a3bd604c019d4d2e),
  OxCaml, release build, the existing OpenXLA 1133497 pin and CUDA 12.9.
- [nanoGPT 3adf61e](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291),
  Python 3.12.3, PyTorch 2.16.0+cu132 with torch.compile. Use Python development
  headers, NumPy and requests. The model seed is 1337 in both frameworks.
- Both implementations use 10,745,088 parameters, 64 × 256 tokens per
  update and 81,920,000 training tokens. The frameworks sample different
  minibatches, dropout masks and initial weights. GPU algorithm choices
  also change rounding. Each validation averages 200 randomly sampled batches.
- The variants were selected after exploratory runs. A pilot with XLA
  autotuning disabled fell to about 37 ms per update and was stopped early.
  The tables contain the full runs of the final trainer and reference.
