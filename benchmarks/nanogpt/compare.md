# GPT-2 training on a single B300

At nanoGPT's original microbatch size of 12 windows, Fox trained
13.2% faster than compiled nanoGPT and 6.1% faster than llm.c with
GELU fusion in both passes. At 64 windows, Fox led nanoGPT by 7.0%
and trailed llm.c by 2.3%. All six trials at each size gave the
same ordering. These figures use Float32 residuals and exact GELU
in Fox.

All rates count training tokens per second, including gradient accumulation,
clipping and AdamW. Each entry gives the median over six fresh processes.
At 12 windows per microbatch we accumulate 40 microbatches for 491,520
tokens per update. At 64 we accumulate eight for 524,288 tokens.
Compare trainers within a window count.

| Windows | Trainer | Tokens/s | Range | vs nanoGPT | vs llm.c |
|---:|:---|---:|---:|---:|---:|
| 12 | nanoGPT | 891,536 | 891,332–892,063 | — | — |
| 12 | llm.c | 951,513 | 950,912–952,572 | — | — |
| 12 | Fox | 1,009,590 | 1,006,657–1,013,061 | +13.2% | +6.1% |
| 12 | Fox + tanh | 1,014,655 | 1,009,164–1,017,933 | +13.8% | +6.6% |
| 12 | Fox + BF16 | 1,049,350 | 1,048,090–1,054,212 | +17.7% | +10.3% |
| 12 | Fox + both | 1,055,034 | 1,053,253–1,058,583 | +18.3% | +10.9% |
| 64 | nanoGPT | 997,545 | 996,364–998,390 | — | — |
| 64 | llm.c | 1,092,062 | 1,091,917–1,092,569 | — | — |
| 64 | Fox | 1,067,453 | 1,066,890–1,068,453 | +7.0% | −2.3% |
| 64 | Fox + tanh | 1,074,870 | 1,072,226–1,075,079 | +7.8% | −1.6% |
| 64 | Fox + BF16 | 1,111,214 | 1,106,363–1,112,640 | +11.4% | +1.8% |
| 64 | Fox + both | 1,115,400 | 1,113,889–1,116,265 | +11.8% | +2.1% |

[All 72 launches](compare.csv) include the launch position, training
time and validation losses at steps 0, 20, 40 and 60.

## What changed

All four Fox runs use cuDNN attention, fused layer normalization and
the online sparse loss kernel. They use the same model,
token files, random seed and optimizer settings.

- **Fox** uses the reference model's erf GELU and keeps the residual stream
  in Float32.
- **Tanh** adds `-tanh-gelu`. This changes both the activation and its
  derivative.
- **BF16** adds `-bf16-residual`. Each block stores its residual stream
  in Bfloat16. The trainable weights, accumulated parameter gradients
  and AdamW state remain in Float32.
- **Both** enables both flags.

Bfloat16 residuals alone improved Fox throughput by 3.9% at 12
windows and 4.1% at 64. At 64 that put Fox ahead of llm.c in all
six trials. Approximating GELU alone added 0.5% and 0.7%.
The combination gained 4.5% at both sizes. Validation loss at step
60 rounded to 8.713 at 12 windows and 8.728 at 64 for all four
Fox settings.

## What the comparison controls

We used [Fox at a1cf8bf](https://github.com/mt-caret/fox/tree/a1cf8bf0714ad3ee1427ed123573eef4b6b715fd),
[nanoGPT at 3adf61e](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291)
and [llm.c at f1e2ace](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a).
All three train a 12-layer model with 12 attention heads, width 768,
context length 1,024, tied token embeddings, Bfloat16 matrix products
and zero dropout. Each reads the same OpenWebText subset of 111,993,191
training and 1,164,533 validation tokens.

Fox and nanoGPT use 124,373,760 parameters and no biases. The
[reference runner](reference.py) uses the upstream training loop with
`torch.compile` on the model, scaled dot product attention, Bfloat16
autocast and fused AdamW. Fox uses XLA's default compiler settings.
At this revision, OCaml calls the compiled accumulation step for each
microbatch and a separate compiled optimizer once per update.

llm.c uses 124,475,904 parameters, biases and a classifier that omits
padding classes. It accumulates gradients in Bfloat16. We used
`-ge 2` to fuse the tanh approximation to GELU in both passes and
`-r 0` to keep activations for the backward pass. This was the fastest
[earlier llm.c configuration](llmc.md) at 64 windows. We held it
fixed at both sizes. At 12 windows, fusing just the forward pass
(`-ge 1`) was slightly faster in that earlier sweep.

The trainers initialize and sample data differently. For instance,
llm.c resets its validation loader each time, while the others draw
fresh windows. Each estimate uses three batches. All 60 updates use
the same linear learning rate ramp. The llm.c argument `-u 2001`
matches the denominator that nanoGPT uses for 2,000 warmup steps.
These short measurements cannot establish that any two settings reach
the same target loss.

## How we timed it

Each process trains through step 60 and validates every 20 updates.
Divide the tokens in steps 21–60 by the training time in those steps.
This excludes startup, compilation during warmup, evaluation and
checkpoint writes. All six programs run one at a time. At each window
count every program runs once in each launch position. Across the
six trials, every program immediately follows each of the other five
once within a trial. Compiler caches can persist between processes,
so the timings do not compare cold starts.

The [native timer](llmc.py) uses cumulative training seconds for Fox
and individual CUDA event times for llm.c. An external monotonic clock
also times both training intervals from the trainers' line-buffered
reports. Across all 60 native launches, the two clocks agreed within
0.008%. For nanoGPT the [reference timer](README.md#read-the-results)
uses a synchronized wall clock around those intervals. The extra
update that upstream takes after its last evaluation is excluded.

## Reproduce

We used an NVIDIA B300 SXM6 AC with a 1,100 W limit, driver 580.196.07,
and 16 physical cores on the GPU's NUMA node of an Intel Xeon 6776P.
The native programs used CUDA 12.9.1, cuBLAS 12.9.1.4 and cuDNN 9.29.0.40.
The Python environment used CPython 3.12.3, PyTorch 2.16.0+cu132,
Triton 3.9.0, cuBLAS 13.4.3.11, cuDNN 9.28.1.4 and NumPy 2.6.0.

Keep the benchmark scripts from this branch. Follow the
[single-GPU build instructions](llmc.md#reproduce) for llm.c. Build
the Fox trainer at `a1cf8bf` with its pinned
[OpenXLA bindings](https://github.com/mt-caret/ocaml-openxla/tree/e992d2873f45063a1b1197944c151b59e5629738)
and the release profile. Fetch the [reference
checkout](README.md#run-the-reference) and [OpenWebText
subset](throughput.md#reproduce). Use a fresh output directory
and set `cores` to CPU IDs near the GPU. Allow about 20 GiB for the
nanoGPT checkpoints across all twelve PyTorch runs.

```bash
export CUDA_VISIBLE_DEVICES=0
taskset -c "$cores" python3 benchmarks/nanogpt/compare.py \
  --fox _build/default/example/gpt/nanogpt/run/train.exe \
  --llmc "$work/llm.c/train_gpt2cu" --nanogpt "$work/nanoGPT" \
  --corpus "$corpus" --output "$work/comparison"
```

For one launch per trainer and setting, append `--trials 1 --batch-size 12`.
The [runner](compare.py) saves each command, trainer log and timing row.
It checks the model settings and rejects missing or nonfinite evaluations.
The PyTorch subprocess uses its Python environment's CUDA libraries.
