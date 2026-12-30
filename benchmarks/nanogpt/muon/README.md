# How much B300 time buys the same validation loss?

Muon processed about 5% fewer tokens per second but spent **34% less wall
time reaching 5.25 nats per token** at a peak rate of 0.015. All four Muon
rates crossed that threshold at the first evaluation after 26.2M targets.
AdamW crossed after 65.5M. We chose 5.25 after looking at the two AdamW
endpoints. The 200-update gaps between evaluations limit the time resolution.

| Hidden matrix update | Warm tokens/s | First score ≤ 5.25, s | B300-hours | Loss at 65.5M |
| --- | ---: | ---: | ---: | ---: |
| AdamW, 0.0006 | 1,009,554 | 107.18 | 0.02977 | 5.2391 |
| Muon, 0.0075 | 960,940 | 70.40 | 0.01956 | 4.4783 |
| Muon, 0.010 | 960,875 | 70.94 | 0.01971 | 4.4577 |
| Muon, 0.015 | 958,405 | 70.39 | 0.01955 | 4.4554 |
| Muon, 0.025 | 957,866 | 70.04 | 0.01946 | 4.4643 |

Each row averages two seeds, 1337 and 1338. [All 60 validation points](curves.csv)
include training and elapsed seconds. **Elapsed time** includes initialization,
compilation and evaluation in the executable. **Training time** includes the
first update. **Warm throughput** divides targets processed after that update
by their training time. For example, the training-only time to the same
threshold was 41.45 s with Muon at 0.015 and 81.26 s with AdamW. A fresh
CUDA compilation cache per process makes short elapsed times noticeably
variable. The data are too sparse to rank the four Muon rates.

## What changed

The model is the 124,373,760-parameter GPT-2 example, with context 1,024
and no dropout. Each update averages four microbatches of 16 sequences.
Training reads the first 65,536,000 consecutive FineWeb targets. Validation
always covers the same 1,310,720 held-out targets. No validation text is used
for the updates.

Only the hidden projection optimizer and its rate change. The other
parameters always use AdamW. All runs use the same 40-update warmup and
1,000-update cosine schedule. The AdamW rate is the example's default.
This comparison leaves open how well a separately tuned AdamW schedule
would do. See the [trainer](../../../example/gpt/nanogpt/README.md) and
the [optimization track](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization)
for the motivation behind separating the hidden projections.

## Repeat the sweep

Build in release mode and set up the CUDA plugin as for the trainer.
Cache the first FineWeb training shard and validation shard before timing.
The first invocation below does that outside the timed runs. The driver
starts ten processes in the measured order. Pass an empty output directory.

```sh
target=example/gpt/nanogpt/run/train.exe
dune build --profile release "$target"
trainer="_build/default/$target"
"$trainer" -cuda -fineweb-shards 1 -sequential -batch-size 16 \
  -gradient-accumulation-steps 4 -steps 1 -schedule-steps 1000 \
  -warmup-steps 40 -eval-iters 4 -eval-batches-per-call 4 \
  -fused-attention -fused-layer-norm -online-loss
python3 benchmarks/nanogpt/muon/measure.py --train "$trainer" muon-results
```

Omit `--train` and its argument to rebuild the CSV from saved logs. The
measurements used one NVIDIA B300 SXM6 AC at 1,100 W, driver 580.196.07,
16 physical CPU cores and a separate CUDA cache for each run. The driver
sets both XLA flags used for the measurements and leaves device selection
and CPU affinity to the caller.
