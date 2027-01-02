# Which speedrun ideas help the decoder learn faster?

For the full-length runs, see [GPU time to 3.28 on FineWeb](target/README.md).
The experiments below compare individual changes and shorter schedules.

A copy head cost about 4% of the training rate on a short FineWeb run,
but cut elapsed time to a validation loss of 4.4 by 28%. Reducing the
classifier to 12,288 sampled classes through the final training phase
also helped. Scoring still used the full vocabulary.

These are screening runs on a single GPU. The 4.4 threshold was chosen
after looking at the curves. For a full 3.28 run with the original
optimization-track architecture, see [the matched comparison](https://github.com/mt-caret/fox/pull/238).

## What changed at 49 million training targets?

Each 512-wide model saw the same 49,152,000 training targets in 1,500
updates of 32,768. The seven attention layers use two head sizes and the
eleven feed-forward layers use squared ReLU. Validation scores the first
262,144 held-out targets every 125 updates. Loss is in nats per target.

The **ordinary** run uses a copy head, trains on up to three prediction
horizons early, samples 6,144 then 12,288 classes with a correction for
negative sampling and finishes with the full classifier. At update 1,226
the affected projections switch from FP8 to Bfloat16. The **compact** run
shrinks five feed-forward layers from 2,048 to 512 hidden units. They
also lose their biases and use Bfloat16 throughout. Other changes in
the table are relative to this compact run.

| One RTX 4090, seed 1337 | Final loss | First step ≤ 4.4 | Seconds to ≤ 4.4 | Final elapsed seconds | Late targets/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 4.11781 | 1,000 | 77.95 | 128.36 | 278,651 |
| Compact | 4.13568 | 1,000 | 69.28 | 113.36 | 317,685 |
| Remove the copy head | 4.35617 | 1,375 | 96.77 | 108.95 | 341,688 |
| Keep sampling 12,288 classes | 4.12593 | 1,000 | 70.92 | 109.04 | 406,318 |
| Predict only the next token | 4.12478 | 875 | 62.51 | 114.14 | 317,551 |

Late throughput counts updates 1,251 to 1,500. For instance, divide
8,192,000 by the difference between training clocks at 1,500 and 1,250.
The intervening validation time is excluded. The elapsed columns include
initialization, compilation, data loading from disk and evaluation.

* The [copy head](https://github.com/KellerJordan/modded-nanogpt/pull/379)
  lets the model predict a token by pointing to earlier occurrences in
  the same document. Without one, the compact model averaged 505,692
  targets/s after update 25, versus 485,956 with one.
* With seed 1338, compact layers again saved time (112.70 vs 127.72
  seconds) at a cost in loss (4.13218 vs 4.11793).
* Sharing the lookup and output weights for 1,225 updates in the
  ordinary model improved final loss to 4.10068 and 4.10656 on the two
  seeds. This also changes their initialization. Training with both a
  sampled classifier and FP8 through the end gave 4.16402 on the
  compact model. These three runs overlapped other work on the machine,
  so use their scores only.
* Averaging weights over the last 250 updates gave a worse final score
  in all ten runs. The gap ranged from 0.0016 to 0.0025. A separate
  inference-time [suffix predictor](https://github.com/KellerJordan/modded-nanogpt/pull/461)
  helped by about 0.001 on the copy models, and by 0.022 without a
  copy head. The table uses current weights and no suffix predictor.

## Does the ranking hold at a larger batch size?

The next runs used 524,288 targets per update and one B300. Each ran
the first 125 updates of a 3,300-update schedule, with 65,536,000
training targets and the same first 2,621,440 validation targets.
Shorter runs favor models that learn early. For example, the auxiliary
loss terms are still large by the end of this test.

| Run | What distinguishes it | Loss | Targets/s after step 25 | Elapsed seconds |
| --- | --- | ---: | ---: | ---: |
| probe-12-block | 12 layers, width 768, FP8 classifier and MLPs | 4.65787 | 1,084,363 | 93.32 |
| probe-narrow | Mixed attention, width 512, sampling, auxiliary targets | 5.30554 | 1,938,148 | 66.02 |
| probe-copy | Add a copy head to probe-narrow | 4.95166 | 1,770,481 | 80.13 |
| probe-compact | Shrink five MLPs in probe-copy | 4.91610 | 1,877,120 | 81.59 |
| probe-noaux | Omit auxiliary targets in probe-copy | 4.52190 | 1,878,144 | 78.52 |
| probe-shared | Share vocabulary weights in probe-noaux | 4.56875 | 1,884,473 | 82.49 |
| probe-wide | Widen probe-shared to 768 | 4.44478 | 1,449,777 | 92.57 |
| probe-default | Use 12 full blocks in probe-wide | 4.39173 | 1,104,533 | 109.06 |

All sampled models in this table use FP8 for attention projections and
train with 14,336 classes per microbatch. The narrow run and the 12-block
control differ in multiple ways. The closest tests of individual choices
are the rows described as changes to another run. The fastest run in
[runs.csv](runs.csv) at this scale, probe-slim, also drops the
sampling correction. It reached 2,027,669 targets/s but finished at
5.02062. The gap between early and final rankings on weight sharing
is another reason to test complete schedules.

## Isolating FP8 in the feed-forward layers

The 125-update screen hid a failure. A 12-block run with FP8 in the
classifier and both feed-forward projections improved from 4.634 to
4.117 between updates 125 and 250. It then got worse at every evaluation.
We stopped the planned 3,300-update run after 750 updates and retested
the entire prefix, including a repeat of the failing configuration.

Each row used the same B300, seed 1337, the first 393,216,000 training
targets from four files with shard-local batching and 10,485,760
validation targets. The model has width 768 and 12 full blocks, a full
FP8 classifier and Bfloat16 attention. Each step accumulates four
microbatches of 128 rows. The two feed-forward projections expand to
3,072 units and contract back to 768. A squared ReLU separates them.

| FP8 feed-forward projections | Loss at 250 | At 375 | At 500 | At 750 | Targets/s after step 25 | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both, fixed scale (original) | 4.11726 | 4.11908 | 4.36449 | 5.24547 | 1,107,042 | 421.05 |
| Both, fixed scale (repeat) | 4.11615 | 4.11607 | 4.40253 | 5.35297 | 1,097,313 | 422.57 |
| Both, lagged scale | 4.12118 | 4.04566 | 4.52519 | 6.99427 | 1,088,564 | 422.16 |
| Expansion only | 4.11977 | 3.94200 | 3.83563 | 3.72052 | 1,048,559 | 437.45 |
| Neither | 4.11514 | 3.93965 | 3.83285 | 3.72318 | 1,014,364 | 449.31 |

FP8 training here includes rounding the incoming gradients. The fixed
scale on the contraction clips squared activations above 224. The lagged
version sets each layer's scale from its peak in the previous update.
Changing the activation scale alone failed to recover the learning curve.
Moving the contraction back to Bfloat16 also changes its gradients, so
this test cannot identify which rounding disrupted training.

All five rows use the 3,300-step learning-rate schedule. Only the first
was stopped early, and its first four shards supply the complete prefix.
The remaining four use the same executable. These results apply to this
batch size and model. In a [smaller-batch test](https://github.com/mt-caret/fox/pull/235),
stopping the derivative at the clipping limit was enough to avoid an
earlier failure over 500 steps.

## Reproduce a trial

[runs.csv](runs.csv) lists the Fox revision and exact flags for every
curve. Each row is one process. Use the locked bindings for the chosen
revision, CUDA 12.9 and a GPU build of the PJRT plugin. These runs used
an RTX 4090 with driver 595.91.07 or a B300 with driver 595.112.13 at
a 1,100 W power limit. Cache the [FineWeb shards](../../../example/gpt/speedrun/README.md)
before timing and allow space for the CUDA and XLA caches. Disable
Triton GEMMs and distributed autotuning, as in these runs.

For example, run the following in a checkout containing this report.
The Python snippet looks up the requested row, checks the revision of
a separate source checkout and runs the published command there.

```sh
report=benchmarks/nanogpt/speedrun
git worktree add --detach ../fox-trial c7391c4
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
python3 - "$report/runs.csv" compact-1337 ../fox-trial >compact.log <<'PY'
import csv, shlex, subprocess, sys
path, name, checkout = sys.argv[1:]
with open(path) as f:
    row = next(r for r in csv.DictReader(f) if r["run"] == name)
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True)
if commit.strip() != row["fox_commit"]:
    raise SystemExit(f"expected {row['fox_commit']}")
cmd = ["dune", "exec", "--profile", "release", "example/gpt/speedrun/train.exe", "--"]
subprocess.run(cmd + shlex.split(row["arguments"]), check=True, cwd=checkout)
PY
python3 "$report/extract.py" --run compact-1337 compact.log >trial.csv
```

[extract.py](extract.py) checks the update and evaluation order, target
counts, clocks and pairing of ordinary and suffix scores. Pass several
`--run NAME LOG` groups to compare runs. A planned run with only an
observed prefix requires an explicit `--stopped NAME LOG LAST_STEP`.
[The curves](curves.csv) keep the prefix at its actual length.
`scheduled_updates` is the requested run length. The learning-rate
horizon can be longer, as indicated by `-schedule-steps` in the arguments.

The training clock includes compilation and new shapes after precision,
vocabulary or optimizer transitions. The elapsed clock starts inside the
trainer and is read after each evaluation.
It includes suffix scoring when enabled. Both clocks exclude building
the OCaml binary. Throughput after update 25 divides the increase in
training targets by the increase in training time from that checkpoint.
Only the immediate next token counts, even when training uses additional
horizons. Small numerical changes between runs are possible.
