# What does one active expert buy on a 4090?

We trained the [512-wide Fox decoder](../../../example/gpt/speedrun/README.md)
on FineWeb. Five of the eleven MLPs use either a single dense projection
pair or a bank of eight. Each token runs one pair. We compare equal numbers
of targets and then allow each architecture roughly 150 seconds of training.

**Routing improved loss at the same token count. Dense models won at
the same training time.** Over 1,500 updates (49.15 million targets), the
eight 1,024-unit experts reduced held-out loss by 0.0451 nats relative to
one 1,024-unit MLP. They took 35% longer. At roughly 150 seconds, the
single 512-unit MLP had processed 46% more tokens than the eight 1,024-unit
experts and finished 0.0823 nats ahead.

### Fixed target count

The last three columns give warm throughput in thousands of tokens per
second by classifier size. The layer column gives the number of experts
times their hidden width. A single expert is an ordinary dense layer.

| Layer | Parameters | NLL | Training s | Process s | 6,144 | 12,288 | 50,304 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 512 | 71.7M | 4.13035 | 105.76 | 116.64 | 601 | 549 | 336 |
| 8 × 512 | 90.0M | 4.10156 | 131.63 | 147.80 | 472 | 440 | 290 |
| 1 × 1,024 | 74.3M | 4.12584 | 111.45 | 123.50 | 554 | 516 | 319 |
| 8 × 1,024 | 111.0M | 4.08079 | 150.93 | 167.64 | 398 | 377 | 261 |

### Matched training time

We chose the number of updates before each run from pilot timings,
rounding to a multiple of twelve. Each schedule switches to 12,288
classes halfway through and uses the full vocabulary for the last
11/60 of training. The learning rate, tail averaging and auxiliary
prediction schedules scale with the number of updates. We reuse the
1,500-update routed run at width 1,024.

| Layer | Updates | Targets | Training s | Process s | Process GPU-hours | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 512 | 2,196 | 71.96M | 147.63 | 157.43 | 0.0437 | 3.99848 |
| 8 × 512 | 1,728 | 56.62M | 148.32 | 162.26 | 0.0451 | 4.06229 |
| 1 × 1,024 | 2,028 | 66.45M | 151.85 | 163.87 | 0.0455 | 4.02645 |
| 8 × 1,024 | 1,500 | 49.15M | 150.93 | 167.64 | 0.0466 | 4.08079 |

These are single-seed results for this short schedule and this GPU.
The best loss at 49 million targets need not predict the best loss
after longer training, or on hardware with faster grouped products.

## Controls

The speedrun variants in
[modded-nanogpt #433](https://github.com/yigitkucuk/modded-nanogpt/blob/4b03203bb36c93986777b2e1c9b6d93cb4fca25b/track_1_short/model/moe.py)
and [#461](https://github.com/ljbro/modded-nanogpt/blob/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short/model/moe.py)
use eight experts of width 1,024. We keep their
layer positions (1, 3, 5, 6 and 8), top-one soft gate, squared ReLU
and 0.01 load penalty. Fox uses grouped Bfloat16 expert products, Gaussian
expansion weights and NorMuon with twelve Newton–Schulz iterations. The
source uses specialized FP8 expert kernels and a different optimizer.
The 512-unit experts are an additional Fox control. For a given width the
dense layer and first expert share the same initial weights. The same
seed preserves the other layers' initialization across all four models.

Each update covers 32,768 real tokens in two microbatches of 16 × 1,024.
Every run uses seed 1337, one cached FineWeb training shard, the copy
head, multiple prediction targets, and the same progression from 6,144
to 12,288 sampled classes to the full vocabulary. The ordinary projections
use FP8 training through the second stage. Compact and routed layers use
Bfloat16 throughout. We score the same 262,144 validation targets twelve
times after initialization. NLL is the full-vocabulary next-token loss
in nats, with Float32 validation loss, no routing penalty, and no suffix
mixture. We report the final weights. [train.csv](train.csv) includes the
extra weight-averaged evaluation.

The trainer's clock includes first-use compilation and excludes evaluation.
Process time also includes initialization, cached data loading, all
evaluations and shutdown. Each process used one GPU, so dividing a time by
3,600 gives GPU-hours. For warm throughput we divide the number of real
tokens by training seconds between update-log endpoints within each stage.
We skip at least the first 25 updates per stage and end at the last multiple
of 25. [validation.csv](validation.csv) records each checkpoint. There is
one process per condition. GPU clocks were unlocked and CPU contention can
affect compilation time. We also sampled GPU memory once a second with
`nvidia-smi` during the first four training runs. The reproduction script
omits that monitor.

## Why routing still costs time

The optimizer updates every expert. At this batch size its matrix products
alone can cost more operations than all the selected expert projections.
For hidden width `h`, residual width `w = 512` and `E` experts, the five
replacement layers project each token through ten matrices. Forward,
input and weight gradients use roughly `6 × 10 × 32,768 × h × w` FLOPs.
Each of the twelve [Newton–Schulz iterations](../../../lib/optim/fox_optim.ml)
forms a Gram matrix, squares it and multiplies its correction into the
matrix. Those products require `12 × 10 × E × 2 × (2w²h + w³)` FLOPs.

| Hidden width | Active projections | Optimizer with one expert | Optimizer with eight |
| ---: | ---: | ---: | ---: |
| 512 | 0.515 TFLOPs | 0.097 TFLOPs | 0.773 TFLOPs |
| 1,024 | 1.031 TFLOPs | 0.161 TFLOPs | 1.288 TFLOPs |

These counts describe only the five replacement layers and treat one
multiply-add as two FLOPs. They omit padding, routing, reductions and
memory traffic. Increasing the number of tokens per update would spread
the same optimizer cost across more tokens and also change the training
schedule.

On a separate short profile at 6,144 classes, the optimizer's matrix
products for all eleven layers took 4.39 ms per update at 1 × 512
and 10.10 ms at 8 × 512. At width 1,024 this rose from 4.84 to 13.19 ms.
These are kernel times for the first trial. The 8 × 1,024 decoder spent
another 10.40 ms in grouped forward and input-gradient products and
6.95 ms in grouped weight gradients. The total time with GPU kernels
active rose from 54.31 to 82.34 ms at this width.

## Reproduce

Use Linux, a CUDA-enabled Fox build environment and a cached first shard.
These runs used OxCaml 5.4.0+ox, Dune 3.25.0, the pinned
[OpenXLA adapter](https://github.com/mt-caret/ocaml-openxla/tree/43379a3ca06ea461a5a8bab6bdb0b0cfc320aaf1),
CUDA 12.9, cuDNN 9.29, driver 595.91.7 and an RTX 4090. All training
arms use one release executable. We leave space for another service by
reducing the allocator reservation from 84% to 56% in both builds. The
service held about 6 GiB. Each run had a fresh CUDA cache directory.
We restricted the process to CPU cores 112–119 on this machine.

Run in the Fox repository with Git 2.38 or newer and the commits below
available locally. The routed decoder and the eight-expert weight
gradient are separate changes.
The following commands reconstruct the measured trees from both commits
in a temporary directory, leaving the checkout unchanged.

```sh
set -eu
study=$PWD/benchmarks/nanogpt/experts
run=$(mktemp -d)
model=c27d4b9e87ca5584c5e10c2b7bc820a699b3c228
gradient=06479163005b211af8226d824eb95609a9068388
tree=$(git merge-tree --write-tree "$model" "$gradient")
test "$tree" = d310bef36a902bf2e3d1dbb3faf668ddf3bf433e
for arm in fallback combined; do
    rev=$model
    if [ "$arm" = combined ]; then rev=$tree; fi
    mkdir "$run/$arm"
    git archive "$rev" | tar -x -C "$run/$arm"
    (
        cd "$run/$arm"
        sed -i 's/~memory_fraction:0\.84/~memory_fraction:0.56/' example/gpt/speedrun/train.ml
        dune build --profile release example/gpt/speedrun/train.exe
        cp _build/default/example/gpt/speedrun/train.exe "$run/$arm.exe"
    )
done
export CUDA_VISIBLE_DEVICES=0
python3 "$study/compare.py" train "$run/train" --trainer "$run/combined.exe"
```

When rebuilt from the archives on this host, both executables matched the
timed binaries byte-for-byte. The combined SHA-256 was
`80a105c493aef50570c509d37611326e26324afe5c522cc98b764d25b66e852f`,
and the fallback was
`593e3fa81c6ea45cdeb1ddbe5bc45104cbc9e42cd6400ebdc02a70484c5d8bd5`.
Use `--only routed` to run one named comparison, or `--from-logs` to
recompute tables from a completed directory.

## Inspect the grouped products

We separately profile short runs with seventeen updates in each classifier
stage. The first three updates of each stage are omitted. The collector
timestamps the four-byte loss downloads. The parser checks for forty
RMSNorm gradients per update and maps expert weight kernels to the
optimized scan HLO. For the optimizer we measure the last 216 matrix
products. Its HLO has six banks with 36 products each, matching the
six groups of twelve iterations. Removing any earlier matrix products
keeps a late classifier gradient out of the measurement. The `standard`
arm uses OpenXLA's ordinary ragged
weight gradients. All other profiles use the same build as training.

### Do the tiled weight gradients help?

We profiled the 8 × 1,024 model in four pairs of processes. The first
and third pairs ran the tiled gradients first. The other two reversed
the order. Each column below gives the median of the four process
summaries for that method. The process summaries use median time
between loss reads and mean kernel times. Active time counts overlapping
kernels only once.

| Updates | Weight gradients | Update ms | Active ms | Grouped weight ms | Scan GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 4–17 | Standard | 87.97 | 82.45 | 7.70 | 4.155 |
| 4–17 | Tiled | 86.74 | 81.97 | 6.78 | 4.218 |
| 21–34 | Standard | 89.10 | 82.55 | 3.89 | 4.626 |
| 21–34 | Tiled | 89.41 | 83.39 | 4.17 | 4.626 |
| 38–51 | Standard | 125.53 | 120.83 | 2.99 | 5.716 |
| 38–51 | Tiled | 125.83 | 121.43 | 3.07 | 5.810 |

All four pairs showed lower grouped weight-gradient and active times
with tiling in the first stage and higher times in the second and third.
Host timings were noisier. In the second pair the standard run took
about five milliseconds longer per update in each of the last two
stages despite spending less time in GPU kernels. We saw no reduction
in scan memory. These measurements cover only the first 51 updates,
with an accelerated classifier schedule. The routing pattern can change
over training, so they cannot establish a whole-run speedup.

### Reproduce the profiles

Use the same shell and set `CUPTI` to a CUDA 13 CUPTI toolkit with headers
in `include` and the library in `lib`.

```sh
trace=8b31bc8e65bdbfabaaee5c5d26a5c53a78f5afcf
git show "$trace":benchmarks/nanogpt/decoder-profile/collect.c > "$run/collect.c"
cc -std=c11 -O2 -fPIC -shared "$run/collect.c" -I"$CUPTI/include" \
  -L"$CUPTI/lib" -Wl,-rpath,"$CUPTI/lib" -l:libcupti.so.13 -o "$run/collect.so"
python3 "$study/compare.py" profile "$run/profile" --pairs 4 --trainer "$run/combined.exe" \
  --fallback "$run/fallback.exe" --collector "$run/collect.so"
```

[profile.csv](profile.csv) gives median update time and mean kernel times
in milliseconds. Each routed update has forty grouped forward or input
gradient launches and twenty grouped weight gradient launches. The dense
models have zero grouped launches. The memory column is XLA's static
allocation total for the training scan. Other executables, libraries and
the allocator reserve also consume GPU memory. The first routed profile
recorded only the scan HLO. The rest also recorded the optimizer HLO,
as does the script.
