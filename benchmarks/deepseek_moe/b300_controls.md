# What routing costs on a B300

The 16B mixture of experts trained at **25,203 tokens/s** on one B300,
over twice the rate of either 16B dense model. A 2.83B dense model
matched for parameters used per token was faster at **51,297 tokens/s**.
It reached a held-out loss of 9.0 nats per token fastest, in **59.22
wall seconds**. A wide 16B dense model reached the same target in
half as many tokens and finished with the lowest loss.

We ran two experiments on one NVIDIA B300 SXM6. First we compared
time to held-out loss across four models trained on identical text.
Then we repeated a fixed batch to isolate the effect of a new kernel
for expert weight gradients.

## Matching model size

The [training example](../../example/deepseek_moe) uses the original
DeepSeekMoE tokenizer with 102,400 entries. We train all 28 layers from
scratch. After a dense first layer, the mixture of experts (MoE) always
runs two shared experts and chooses six of 64 routed experts for each
token. The other models use dense SwiGLU layers throughout.

| Model | Width | Heads | Feed-forward width after layer 1 | Total parameters | Active per token |
|---|---:|---:|---:|---:|---:|
| MoE | 2,048 | 16 | 1,408 per expert | 16,375,728,128 | 2,828,650,496 |
| Active | 2,048 | 16 | 11,280 | 2,827,765,760 | 2,827,765,760 |
| Total | 2,048 | 16 | 92,944 | 16,374,843,392 | 16,374,843,392 |
| Wide | 6,144 | 48 | 21,104 | 16,378,189,824 | 16,378,189,824 |

Active and Total hold attention, embeddings and the first layer fixed.
Their feed-forward widths match the active or total parameter budget to
within 0.04%. Wide spreads a similar total budget across wider attention,
embeddings and feed-forward layers, including the first layer. It preserves
the head dimension. Its initialization standard deviation decreases by a
factor of √3 to account for the wider residual stream. Parameter counts
include both complete embedding and output matrices. They describe model
size. Computational cost also depends on tensor shapes and routing.

## Time to held-out loss

Every run takes the same 72 consecutive 4,096-target windows from Tiny
Shakespeare, one SGD update per window. The [curves](b300_full.csv)
measure mean next-token cross-entropy in nats per DeepSeek token at
initialization and every 12 updates on all eight held-out windows. Only
the MoE objective includes a routing penalty. All validation scores
exclude the penalty. We use seed 42, Bfloat16 projections, Float32 master
weights, fused causal attention, norm clipping at one and retained
activations. Unless marked uncached, MoE runs keep Bfloat16 copies
of expert weights alongside the master weights. All four models ran at
both learning rates in the same order of MoE, Active, Wide, Total.

| Model | Rate | Final loss | Steady tokens/s | Live GiB | Targets to 9.0 | Steady s to 9.0 | Wall s to 9.0 | Epoch wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active | 0.01 | 8.9804 | 51,155 | 10.65 | 294,912 | 5.68 | 60.52 | 60.52 |
| MoE | 0.01 | 8.9598 | 25,129 | 88.96 | 294,912 | 11.57 | 99.36 | 99.36 |
| MoE (uncached) | 0.01 | 8.9598 | 23,866 | 61.12 | 294,912 | 12.19 | 95.42 | 95.42 |
| Total | 0.01 | 9.1302 | 10,180 | 61.11 | — | — | — | 87.95 |
| Wide | 0.01 | 8.4236 | 10,770 | 61.13 | 196,608 | 17.89 | 73.72 | 84.60 |
| Active | 0.02 | 8.4329 | 51,297 | 10.65 | 196,608 | 3.76 | 59.22 | 61.49 |
| MoE | 0.02 | 8.4164 | 25,203 | 88.96 | 196,608 | 7.66 | 90.22 | 94.61 |
| Total | 0.02 | 8.6245 | 10,230 | 61.11 | 245,760 | 23.65 | 83.19 | 88.90 |
| Wide | 0.02 | 8.1479 | 10,780 | 61.13 | 98,304 | 8.74 | 61.56 | 83.31 |

Steady times count updates after the first and exclude validation. They
include data transfers and waiting for the loss. The token rate divides
the last 71 updates' 290,816 targets by their total time. Wall times start
before the dataset loads and include parameter initialization, compilation,
training and evaluation. Live GiB measures resident tensors between updates.
Compilation, temporary buffers and allocator reservations can require
more memory. The target is the first evaluation at or below 9.0 nats.
A dash indicates that no such score was observed.

At learning rate 0.02, MoE used **39.68 GPU seconds per million
targets** during steady training, compared with 97.75 for Total, 92.77
for Wide and 19.49 for Active. MoE needed fewer steady seconds than both
16B dense models to reach 9.0. But the first twelve updates, including
setup, compilation and evaluation, took 83.60 wall seconds for MoE.
Wide had already reached 9.0 in 61.56 seconds. This short run rewards
low startup costs as well as fast updates.

At 0.01, caching expert weights raised throughput by 5.3% at the cost
of 27.84 GiB of additional live buffers. The uncached run finished
3.94 wall seconds sooner. Its validation curve stayed within 0.00004
nats of the cached run. The nine training processes used 0.2131
GPU-hours including startup and exit.

The GPU clocks varied with the workload. In the rate 0.02 runs,
median clocks were 1,987 MHz for MoE, 1,642 for Active, 1,425 for
Total and 1,364.5 for Wide. We sampled once per second during each
process and kept samples with GPU utilization above 65%. The timings
include the effect of these clock changes.

We used one seed per setting. The first evaluation below a target can
lag the actual crossing by several updates. One Shakespeare epoch cannot
establish pretraining efficiency.

## Tiling expert weight gradients

The comparison above uses stock OpenXLA expert gradients throughout.
Here we change only that part of the backward pass. The forward pass
and input gradients use the same grouped products in both runs.
The tiled implementation assigns each CUDA program a 128 × 64 tile of
one expert's weight gradient. The program walks that expert's rows in
groups of 32, masks the tail, accumulates in Float32 and writes
Bfloat16. An expert with no rows gets a zero gradient.

Each process starts from seed 42, uses SGD at 0.01 and keeps the Bfloat16
expert weights cached. It repeats the same training batch for nine
updates. The [measurements](b300_tiled.csv) include the first update and
its compilation cost. The table gives medians of updates 2–9 and divides
the targets per update by the median duration. The last objective is the
training loss including the balance term. Repeating the same data makes
this a timing experiment.

| Windows | Expert gradient | Update ms | Tokens/s | GPU active ms | Gradient ms | Last objective |
|---:|---|---:|---:|---:|---:|---:|
| 1 | OpenXLA | 164.15 | 24,953 | 155.57 | 42.19 | 10.293727 |
| 1 | Tiled | 147.55 | 27,760 | 139.45 | 24.70 | 10.293740 |
| 4 | OpenXLA | 450.15 | 36,397 | 441.09 | 139.49 | 10.482562 |
| 4 | Tiled | 399.25 | 41,037 | 391.33 | 72.03 | 10.482566 |

GPU active time is the union of kernel and transfer intervals between
blocking scalar reads in the CUPTI trace. The gradient column sums the
54 weight-gradient kernels across 27 routed layers per update. For
OpenXLA we infer their time from 54 otherwise unnamed fusion kernels.
The tiled kernels identify both expert matrix shapes by name.
Summed kernel times can include overlapping work.

The new gradient kernel cut median update time by 16.6 ms with one
window and 50.9 ms with four. The two implementations' training
objectives differed by at most 0.00015 nats across all nine updates.

The average gain was smaller. One tiled update took 255.1 ms at batch
one and another took 508.1 ms at batch four. Counting every update
after the first gives the following costs.

| Windows | Gradient | Mean update ms | Tokens/s | GPU seconds / million targets |
|---:|---|---:|---:|---:|
| 1 | OpenXLA | 164.94 | 24,834 | 40.27 |
| 1 | Tiled | 162.15 | 25,261 | 39.59 |
| 4 | OpenXLA | 451.41 | 36,295 | 27.55 |
| 4 | Tiled | 411.88 | 39,779 | 25.14 |

The tiled code ran first at each batch size. The four processes took
81.48, 77.24, 82.03 and 83.67 seconds in launch order, totaling 0.0901
GPU-hours including initialization and compilation. With eight timed
updates per run, a single slow update has a large effect. The runs were
too short to compare clock speeds reliably.

## Reproduce

Use one otherwise idle B300, a configured Fox opam switch and the
[CUDA setup](../../example/deepseek_moe). The runs used 16 CPU cores and
a GPU power limit of 1,100 W. Each invocation starts a fresh process
and preallocates 84% of device memory. All runs shared a CUDA driver
cache directory. Only the fixed-batch experiment recorded CUPTI
activities. The following commands collect application timings without
a profiler.

| Implementation | Fox revision | Binary | SHA-256 prefix |
|---|---|---|---|
| Original grouped products | `b1866f0` | `controls` | `631636a76b8e` |
| Tiled expert gradients | `b03810b` | `tilepub` | `0835ddc648d2` |

Both builds used the same OpenXLA adapter and CUDA plugin (SHA-256
prefixes `089b752e0b37` and `bdfafddd8906`). Run from the repository
root with both revisions available locally.

```bash
set -eu
scratch=$(mktemp -d)
logs="$scratch/epochs"
uv run example/deepseek_moe/data/prepare.py "$scratch/ids"
echo "5cc27d9a17d022675feed6a30899ff435a10dfe5bb6a5fe2846e2481679d8ba2  $scratch/ids" | sha256sum -c -
for rev in b1866f0 b03810b; do
  git worktree add --detach "$scratch/$rev" "$rev"
  opam exec -- dune build --profile release --root "$scratch/$rev" example/deepseek_moe/full.exe
done
unset NVIDIA_TF32_OVERRIDE
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OCAMLRUNPARAM=b,s=1M
export CUDA_CACHE_PATH="$scratch/driver"
mkdir -p "$CUDA_CACHE_PATH"
train () {
  local rev=$1
  shift
  opam exec -- "$scratch/$rev/_build/default/example/deepseek_moe/full.exe" \
    -tokens "$scratch/ids" -layers 28 -time 4096 -memory-fraction 0.84 \
    -keep-activations "$@"
}
fixed () {
  local rev=$1 batch=$2
  train "$rev" -batch-size "$batch" -steps 9 -cache-experts > "$scratch/$rev-$batch.log"
}
epoch () {
  local mode=$1 rate=$2
  local dir="$logs/$mode-$rate"
  shift 2
  mkdir -p "$dir"
  train b1866f0 -epoch -learning-rate "$rate" "$@" > "$dir/1.log"
}
for batch in 1 4; do
  fixed b03810b "$batch"
  fixed b1866f0 "$batch"
done
for rate in 0.01 0.02; do
  epoch moe "$rate" -cache-experts
  epoch active "$rate" -dense active
  epoch wide "$rate" -dense wide
  epoch total "$rate" -dense total
done
epoch uncached 0.01
```

Use the same parser for your epoch logs and the checked-in results.

```bash
bench=benchmarks/deepseek_moe
python3 "$bench/epoch.py" collect "$logs" > "$scratch/measured.csv"
python3 "$bench/epoch.py" report "$scratch/measured.csv" --target 9
python3 "$bench/epoch.py" report "$bench/b300_full.csv" --target 9
```

To include every timed update in the fixed-batch comparison, calculate
cost from their total time. This also prints the median for comparison
with the kernel trace.

```bash
python3 - "$scratch" <<'PY'
import re
import statistics
import sys
from pathlib import Path

for batch in (1, 4):
    for revision in ("b1866f0", "b03810b"):
        text = (Path(sys.argv[1]) / f"{revision}-{batch}.log").read_text()
        times = list(map(float, re.findall(r"update_s=(\S+)", text)))
        if len(times) != 9:
            raise ValueError("Expected nine updates")
        warm = times[1:]
        rate = 4096 * batch * len(warm) / sum(warm)
        print(batch, revision, f"median {1000 * statistics.median(warm):.2f} ms",
              f"{rate:,.0f} tokens/s", f"{1e6 / rate:.2f} GPU s/million")
PY
```
