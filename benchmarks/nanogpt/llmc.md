# Fox and llm.c on one B300

We trained the 124M GPT-2 model on the same OpenWebText token files,
one trainer at a time. Each entry is the median training rate in tokens
per second over four fresh processes. [Every trial](llmc.csv) includes
validation losses and a wall-clock check.

| Windows × microbatches | Fox | llm.c default GELU | llm.c `-ge 1` | llm.c `-ge 2` |
|---:|---:|---:|---:|---:|
| 12 × 40 | 987,824 | 959,334 | 963,572 | 955,770 |
| 24 × 20 | 1,019,152 | 1,018,222 | 1,025,990 | 1,029,807 |
| 40 × 12 | 1,027,443 | 1,049,663 | 1,064,498 | 1,072,418 |
| 64 × 8 | 1,059,572 | 1,091,473 | 1,093,957 | 1,109,656 |

At 12 windows, even the slowest Fox run exceeded the fastest llm.c
run. At 24, Fox and the default GELU setting had overlapping ranges.
At 40 and 64 every llm.c run was faster. At 64, Fox trailed the
default by 2.9% and the fastest setting by 4.5%.

The first three rows process 491,520 tokens per update. The last row
processes 524,288. Compare across a row. Larger microbatches trade memory
for fewer launches and fewer additions to the gradient accumulator.

## What was timed

We used [Fox at 9d4cc3b](https://github.com/mt-caret/fox/tree/9d4cc3b9c6e833a741d7058785abf2ee56dc9b33)
and the [CUDA trainer from llm.c](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu).
For each batch size, each trainer and setting ran once in each of the
four positions. Each process used a fresh CUDA cache. All trials used
BF16 matrix products, cuDNN attention, 1,024-token sequences, no dropout,
Float32 master weights and AdamW. Each ran 60 optimizer updates, including
gradient accumulation and clipping. The initial learning rate and warmup
matched over those steps.

- Exclude updates 1–20, all evaluation and startup. Count the tokens in
  updates 21–60 and divide by the total training seconds in those updates.
- Fox reports cumulative training time at validation. Take the difference
  between steps 60 and 20.
- llm.c reports CUDA event times for each update. Add the raw milliseconds.
  Its final tokens/s field is an exponential moving average.
- As an independent check, time the two training intervals from the end
  of a validation report through the next update report at step 40 or 60.
  The rates from the outside clock differed by less than 0.01% in
  every trial.

We disabled recomputation in llm.c (`-r 0`) because these models fit in
memory. The [pinned source](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu#L1516)
defaults to separate GELU kernels. The other columns enable cuBLASLt
GELU in the forward pass (`-ge 1`) and in both passes (`-ge 2`).

## What differs

This measures two complete implementations. Validation loss went from
10.96 to 8.71–8.73 for Fox and from 10.99 to 8.71–8.78 for llm.c.
These short runs cannot establish convergence or equal quality.

- Fox uses 124,373,760 parameters, no linear biases, exact GELU and
  Float32 residuals and accumulated gradients. The classifier normalizes
  across 50,304 classes, including the padded entries.
- llm.c uses 124,475,904 parameters, biases, a [tanh approximation to GELU](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/gelu.cuh),
  BF16 residuals and gradients, and [stochastic rounding](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh)
  on weight updates. Its [classifier](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh)
  normalizes across 50,257 classes and computes loss and logit gradients
  together.
- Fox samples random windows. llm.c reads contiguous windows from its
  data loader. The trainers have different initializations, logging
  intervals and synchronization points.

See [the compiled PyTorch comparison](throughput.md) for a separate
experiment against the original nanoGPT model.

## Reproduce

These runs used one NVIDIA B300 SXM6 AC with a 1,100 W power limit,
driver 580.196.07, CUDA 12.9.1, cuBLAS 12.9.1.4 and cuDNN 9.29.0.40.
Each trainer used four CPU cores on the GPU's NUMA node of an Intel
Xeon 6776P. Use `nvidia-smi topo -m` to choose cores on another host.

For an exact repeat, keep the runner from this branch and build the
trainer at [9d4cc3b](https://github.com/mt-caret/fox/tree/9d4cc3b9c6e833a741d7058785abf2ee56dc9b33)
with [its CUDA setup](https://github.com/mt-caret/fox/blob/9d4cc3b9c6e833a741d7058785abf2ee56dc9b33/README.md#device-values-and-cuda).
The runner also works with the current trainer.
Use a fresh directory for `work` and point `corpus` at the
[OpenWebText files](throughput.md#reproduce) from the earlier comparison.
We used 111,993,191 training tokens and 1,164,533 validation tokens.
The [runner](llmc.py) copies each file with a 1,024-byte header for llm.c.
It leaves the original files intact.

```bash
set -eu
git clone https://github.com/karpathy/llm.c "$work/llm.c"
git -C "$work/llm.c" checkout f1e2ace651495b74ae22d45d1723443fd00ecd3a
git clone https://github.com/NVIDIA/cudnn-frontend "$work/llm.c/cudnn-frontend"
git -C "$work/llm.c/cudnn-frontend" checkout 35fd7b0d0e1d4952b904c79341c5e84e3af0a328
make -C "$work/llm.c" train_gpt2cu USE_CUDNN=1 PRECISION=BF16 \
  NO_MULTI_GPU=1 NVCC_LDLIBS=-lnvrtc GPU_COMPUTE_CAPABILITY=103

opam exec -- dune build --profile release example/gpt/nanogpt/run/train.exe
export CUDA_VISIBLE_DEVICES=0
taskset -c 64,80,96,112 python3 benchmarks/nanogpt/llmc.py \
  --fox _build/default/example/gpt/nanogpt/run/train.exe \
  --llmc "$work/llm.c/train_gpt2cu" --corpus "$corpus" --output "$work/results"
```

The default runs all 64 processes serially. For a shorter check, append
`--batch-size 12 --trials 1`. Each directory contains the raw training log
and exact command. The runner writes `llmc.csv` as the trials finish.
