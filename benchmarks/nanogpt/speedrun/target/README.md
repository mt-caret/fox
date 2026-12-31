# GPU time to 3.28 on FineWeb

All three seeds of the 12-block model reached 3.28 on the 3,300-update schedule.
The median was **0.422 B300-hours** including startup and validation.
The [earlier Fox run](https://github.com/mt-caret/fox/pull/238) took
0.649 B300-hours. The newer recipe saved
35.0% of elapsed GPU time across two different B300 rentals.
Both used the same held-out data and checked loss every 125 updates.

A 3,000-update schedule reached the target at **2,875 updates**
in 0.391 B300-hours with seed 1337. This run used
1,507,328,000 training targets through the first crossing, saving
7.2% of elapsed time against the same seed on the longer schedule.
It moved the second sampled vocabulary to update 1,660 and the last tied
FP8 update to 2,436. The learning rate cooled down sooner. Only the
3,300-update schedule has three seeds.

See [the sparse decoder study](grouped/README.md) for the follow-up with a grouped classifier, input prefetch and learned bigram and trigram tables.

## Full schedules

| Decoder | Seed | Updates | Final loss | First ≤3.28 | Loss then | Training GPU-h then | Elapsed GPU-h then | Warm targets/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 1337 | 3,300 | 3.31101 | — | — | — | — | 1,534,815 |
| 12 blocks | 1337 | 3,300 | 3.25502 | 3,125 | 3.26759 | 0.3849 | 0.4219 | 1,187,954 |
| Mixed, longer schedule | 1337 | 4,000 | 3.28651 | — | — | — | — | 1,538,482 |
| 12 blocks | 1338 | 3,300 | 3.25527 | 3,125 | 3.26792 | 0.3848 | 0.4219 | 1,186,479 |
| 12 blocks | 1339 | 3,300 | 3.25403 | 3,125 | 3.26670 | 0.3855 | 0.4225 | 1,185,697 |
| 12 blocks, 3,000 steps | 1337 | 3,000 | 3.26956 | 2,875 | 3.27782 | 0.3561 | 0.3914 | 1,183,118 |

A dash means the run missed the target. Warm throughput averages all
updates **after update 25** through the final update. The training
clock includes later compilation and excludes evaluation.

* In the first 12-block run (seed 1337), validation fell from
  3.28218 at update 3,000 to 3.26759 at 3,125. It took
  1,638,400,000 targets. Continuing through 3,300 gave
  3.25502. The separate suffix score at 3,125 was 3.26748.
* At a looser target the ordering reversed. The mixed model reached
  3.50 in 657 seconds, versus
  729 seconds for the 12-block model
  with the same seed. It was faster per target and had worse final
  loss. The ranking depends on the stopping point.

## Where the time went

For seed 1337, 730 of the 818 seconds saved came from
processing the **same target count** faster. At update 3,125 the
[earlier run](https://github.com/mt-caret/fox/blob/6f37ba0b56529e4c59affc1191559905a56ddbda/benchmarks/nanogpt/normuon/curves.csv)
had taken 2249.2 seconds to reach 3.28849.
The new run took 1518.9 seconds to reach 3.26759.
The remaining 88 seconds were the extra 125 updates and evaluation
the earlier recipe needed. The checkpoint interval limits how precisely
we can measure the difference in targets needed.

## Training recipe

The full model has twelve attention and twelve feed-forward layers.
The mixed model has eleven feed-forward layers and seven attention
layers, five with half-width heads. Both are 768 wide. Each 3,300-update
run uses NorMuon with twelve Newton–Schulz iterations, a copy head
and biases. Each microbatch trains on 20,480 classes at first and
30,720 from update 1,826. Every distinct target and the copy gate
are present. Negative classes carry a sampling correction.

Through update 2,680 the model shares the lookup and output weights.
It uses FP8 in the classifier, attention projections and expanding
feed-forward projection. The contracting projection uses Bfloat16
throughout, following [an earlier instability](../README.md#isolating-fp8-in-the-feed-forward-layers).
After that switch all of these projections use Bfloat16, and the
two vocabulary matrices train independently. When the schedule length changes,
both switch points move in proportion to total updates.

## Short experiments on the same machine

Each row adds one change to the preceding row. Every run uses seed
1337 and the first 125 updates of the 3,300-update schedule, or
65,536,000 training targets. Each validation scores 2,621,440 targets.
The first row already uses the full 12-block model with biases and
FP8 in the classifier and MLP expansion.

| Pilot ID | Change | Loss | Warm targets/s | Elapsed seconds |
|---|---|---:|---:|---:|
| plain | Starting point | 4.64074 | 1,130,517 | 97.4 |
| att | Use FP8 in attention projections | 4.66114 | 1,183,340 | 95.0 |
| plus | Add the copy head | 4.35166 | 1,130,754 | 113.9 |
| tie | Share vocabulary weights | 4.36265 | 1,121,161 | 110.1 |
| full | Sample 20,480 classes | 4.37801 | 1,247,867 | 109.0 |
| mix | Use mixed-width attention and fewer layers | 4.44203 | 1,637,505 | 94.9 |

The copy head gave the largest early loss improvement. Sharing weights
changes their initialization as well. These pilot observations rank
early learning, with no guarantee about the final ordering.

## How we measured

Each row in [runs.csv](runs.csv) starts a fresh process on the same B300
SXM6 with a 1,100 W limit, driver 580.196.07 and 16 physical CPU cores
on a Xeon 6776P. Each run uses a new CUDA cache directory. During part
of the third 12-block run, a low-priority CPU-only
portability check ran on three cores of the other socket. The GPU
remained dedicated to training. We prepared the FineWeb files and built
the executable before timing. The trainer
verifies the cached shards again on its elapsed clock. One update
uses four microbatches of 128 sequences of length 1,024 unless the row
specifies another schedule. A sequence contributes 1,024 next-token
targets. We start a new shard when the next update would cross its
boundary. Rows with different batch schedules can skip different tails.

Training seconds include the input pipeline, staging, first training
compilation, recompilations, synchronization on the loss and optimizer
updates. Elapsed seconds also include startup inside the trainer and
all validation through the reported checkpoint. Validation runs before
training, every 125 updates and at the final update. The table uses the
first observed crossing, without interpolation. Each hour on the timer
costs one GPU-hour here. Billing also covers staging the machine and
the time between runs.

After the six 125-update pilots, each validation uses 10,485,760
held-out targets. The model scores every class. With `-score-suffix`
we also time and report a second predictor that uses previous tokens
in the same document. Only the ordinary model loss determines the
main result. [curves.csv](curves.csv) keeps both scores. The pilot
evaluations are shorter and should only be compared with each other.

The [earlier NorMuon pair](https://github.com/mt-caret/fox/pull/238)
used a different B300. We retained its corpus, held-out prefix, loss
threshold and checkpoint interval. Changes to both the architecture
and training rule mean this comparison measures a recipe. It cannot
isolate framework overhead.

## Reproduce a measurement

Rebuild the training tree from [#248](https://github.com/mt-caret/fox/pull/248),
[#249](https://github.com/mt-caret/fox/pull/249), [#250](https://github.com/mt-caret/fox/pull/250)
and [#252](https://github.com/mt-caret/fox/pull/252) in a separate
worktree. Run the following in a clone with `origin` pointing at
`mt-caret/fox`. The [cache command](https://github.com/mt-caret/fox/pull/263) downloads and checks the validation
shard and the first 22 training shards, about 4.6 GB. For one run you
can set `-shards` to the value in its manifest row. Keep the same
`XDG_CACHE_HOME` for the trainer.

```sh
set -eu
report=$PWD/benchmarks/nanogpt/speedrun/target
git fetch origin \
  1641cacb709116f7d1e3198a16478984c60410f3 \
  044c27b6ba455d7dc889728697b10383e488e92f \
  0e500da2f7c086caab75cd182dde6bcbd723cc98 \
  527af58783e23f14108a9c3d06dfe479db0b82a4
git fetch origin 663ab49cc22d5a60e65dc75ac76143dcc4fbd519
git worktree add --detach ../speedrun-cache 663ab49
(cd ../speedrun-cache && dune exec example/datasets/cache_fineweb.exe -- -shards 22)
git worktree add --detach ../speedrun-training 1641cac
cd ../speedrun-training
for head in 044c27b 0e500da 527af58; do
  git merge --no-edit "$head"
done
test "$(git rev-parse 'HEAD^{tree}')" = 6fddda0b688450583890b51643101d68e617c8d8
```

Use the training checkout's locked dependencies. Build the
[matching adapter](https://github.com/mt-caret/ocaml-openxla/tree/43379a3ca06ea461a5a8bab6bdb0b0cfc320aaf1)
and its CUDA plugin. Set `OPENXLA_LIBRARY` and `OPENXLA_GPU_PLUGIN`
to the resulting libraries. The recorded runs paired this adapter with
the CUDA plugin built at [d323f93](https://github.com/mt-caret/ocaml-openxla/commit/d323f93a28e8315197dbd4183d262e79df7fecf3).
With the switch active, run one command from
the manifest. The example below computes the two curves for one run
and keeps the original CSV files intact.

```sh
run=dashbroad1-go
dune build --profile release example/gpt/speedrun/train.exe
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OCAMLRUNPARAM=b,s=1M
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
export CUDA_CACHE_PATH="$(mktemp -d)"
python3 - "$report/runs.csv" "$run" >"$run.log" <<'PY'
import csv, shlex, subprocess, sys
manifest, name = sys.argv[1:]
with open(manifest) as f:
    row = next(r for r in csv.DictReader(f) if r["run"] == name)
tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True)
if row["tree"] != tree.strip():
    raise SystemExit(f"expected source tree {row['tree']}")
exe = "_build/default/example/gpt/speedrun/train.exe"
subprocess.run([exe, *shlex.split(row["arguments"])], check=True)
PY
python3 "$report/../extract.py" --run "$run" "$run.log" >"$run.csv"
```

To check the published numbers without running a GPU job, use
[summarize.py](summarize.py). It checks the batch schedules and
validation prefixes against the manifest. It uses the training time
recorded at update 25 in that file to check all later throughput
figures. The summary reports the first
evaluation at or below the chosen loss. A blank crossing means the
run never reached that loss at an evaluation.

```sh
cd "$report"
python3 summarize.py | diff -u summary.csv -
python3 summarize.py --target 3.5
```
