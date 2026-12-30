# FP8 attention projections on a B300

Using FP8 for the packed query, key and value (QKV) projection raised
median training throughput by **4.1%** on one NVIDIA B300 SXM6.
Using FP8 for the attention output projection as well raised the gain
to **4.6%**. QKV alone delivered most of the speedup.

Each column shows the median of three fresh processes. We ran all
three configurations with each of seeds 1337, 1338 and 1339. We rotated
the order to put each configuration first, second and last once.

| Run | Tokens/s | Update ms | Elapsed s | Val nats | GEMMs | Packed QKV | SDPA | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1,057,074 | 495.98 | 59.36 | 5.48408 | 19.80 | 5.28 | 7.21 | 24.37 |
| QKV | 1,100,874 | 476.25 | 58.34 | 5.46585 | 17.28 | 5.20 | 7.09 | 25.27 |
| Both | 1,105,928 | 474.07 | 57.18 | 5.46314 | 16.37 | 5.15 | 7.04 | 25.84 |

In the [paired measurements](projections.csv), QKV beat Base by
3.8–4.8% across seeds. Adding the output projection to QKV changed
throughput by +1.13%, +0.53% and −0.43% in seed order. Its incremental
benefit is less certain. With seed 1337, the run with both options
took 0.40 seconds longer end to end than Base. The loss differences
changed sign between seeds. These short runs cannot
establish which configuration reaches a target loss fastest.

At the median rates, Base, QKV and Both took 0.946, 0.908 and 0.904 GPU
seconds per million training targets. The nine processes used 0.151
GPU-hours including startup and exit. GPU clocks varied with the
workload. The medians of the per-run median clocks in the timed
interval were 1,882, 1,920 and 1,935 MHz, respectively, from
one-second device samples.

## What changed

All runs use the same [12-block decoder](../../../example/gpt/speedrun)
with a 50,304-class output vocabulary and 162,354,816 parameters.
They train the full classifier and both feed-forward matrices in FP8.
Base uses Bfloat16 attention projections. QKV adds `-fp8-qkv full`. Both
also adds `-fp8-attention-output full`. The attention operation itself
uses the same cuDNN implementation in all runs.

Each FP8 projection rounds activations, weights and the incoming gradient
to E4M3FN. Its forward product and both backward products can then use
FP8 operands. With twelve blocks, each option moves another 36 products
from Bfloat16 to FP8. The traces contain 75, 111 and 147 FP8 GEMMs per
microbatch respectively. Master weights stay in Float32.

We measure throughput over updates 26–50. Each update processes eight
microbatches of 64 sequences of 1,024 targets, or 524,288 targets.
The training timer includes batch preparation, the optimizer and waiting
for each loss. Elapsed seconds cover the entire process from loading
cached data through final validation, including initialization and
compilation. Validation uses the same first 1,572,864 FineWeb targets,
the full vocabulary and Float32 loss calculation.

The last four columns are summed GPU kernel milliseconds per
**microbatch**. We use the [decoder profile](README.md) intervals
between consecutive training losses within one update. Each interval
captures a backward pass and the next forward pass. Seven intervals
per update give 175 observations per run. They exclude optimizer and
evaluation kernels and do not include host time.

- **GEMMs** includes all 147 matrix products and their split-K reductions.
- **Packed QKV** covers query/key normalization and rotation in both directions.
- **SDPA** covers the cuDNN attention kernels.
- **Other** includes FP8 conversions, layout changes, normalization outside
  attention, the loss and remaining kernels.

With both options the median time in matrix products fell by 3.43 ms
per microbatch, while the kernels grouped under Other took 1.47 ms
more. Enabling just the output projection on top of QKV saved 0.91 ms
in products but added 0.57 ms under Other. The trace attributes time
to whole kernels, so work fused into a conversion cannot be timed
separately.

## Reproduce

The runs used Fox `af4b29a`, the same release executable in every process
(SHA-256 prefix `38b66236c2dd`), OpenXLA adapter `089b752e0b37` and CUDA
plugin `bdfafddd8906`. We used 16 CPU cores and one GPU with a 1,100 W
power limit. Each process preallocated 84% of device memory. The FineWeb
data were cached across processes. Each process used its own fresh CUDA
driver cache. Use Python 3.10 or newer to display the recorded results.

```sh
python3 -B benchmarks/nanogpt/decoder-profile/projections.py
```

To collect new results, follow the [CUDA, FineWeb and CUPTI setup](README.md)
and run from the repository root. Preload training shard 1 and validation
shard 0. Use a separate directory for each process.

```bash
set -eu
profile=benchmarks/nanogpt/decoder-profile
work=$(mktemp -d)
cc -std=c11 -O2 -fPIC -shared "$profile/collect.c" -I"$CUDA_HOME/include" \
  -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -l:libcupti.so.13 \
  -o "$work/collect.so"
dune build --profile release example/gpt/speedrun/train.exe
unset NVIDIA_TF32_OVERRIDE
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OCAMLRUNPARAM=b,s=1M
measure () {
  local dir="$work/$1" seed=$2
  runs+=("$dir")
  shift 2
  mkdir -p "$dir/cache"
  CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_PATH="$dir/cache" \
    CUDA_INJECTION64_PATH="$work/collect.so" TRACE_OUT="$dir/activities.tsv" \
    _build/default/example/gpt/speedrun/train.exe \
      -cuda -devices 1 -batch 64 -accumulation 8 -steps 50 -schedule-steps 3300 \
      -gap 25 -validation 24 -shards 1 -seed "$seed" -validation-f32 \
      -record-rates -bias -optimizer normuon12 -shard-local \
      -fp8-head full -fp8-mlp full -fp8-dscale 64 "$@" > "$dir/run.log"
}
run_set () {
  local seed=$1 mode
  shift
  for mode in "$@"; do
    case "$mode" in
      base) measure "$seed-$mode" "$seed" ;;
      qkv) measure "$seed-$mode" "$seed" -fp8-qkv full ;;
      both) measure "$seed-$mode" "$seed" -fp8-qkv full -fp8-attention-output full ;;
    esac
  done
}
runs=()
run_set 1337 base qkv both
run_set 1338 qkv both base
run_set 1339 both base qkv
python3 -B "$profile/projections.py" --capture "${runs[@]}"
```

Add `--csv` to write one row per run. Each seed needs all three
configurations. The collector uses the B300 kernel names observed in
this build and checks the counts in each interval. The parser may need
updating on other GPU generations or cuBLAS versions.
