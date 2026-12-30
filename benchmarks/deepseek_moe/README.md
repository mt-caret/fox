# Does sparse routing save training time?

For the original tokenizer, see the [two-layer controls](full.md),
the [16B model on one B300](b300.md) and the [28-layer dense controls
and expert gradient timings](b300_controls.md).

On one RTX 4090, the medium mixture of experts (MoE) reached a held-out
loss of 1.70 nats per character in **14.05 seconds**. The two dense
Transformers with the same total parameter budget took 19.93 and 21.81
seconds. A smaller dense Transformer matched for parameters used per
token took just **6.59 seconds**. In the tiny runs, every dense control
beat the MoE to this target.

These measurements use the [DeepSeekMoE example](../../example/deepseek_moe)
on Tiny Shakespeare. They compare training from random initialization.
Training a 16B checkpoint on its original corpus would be a different
experiment.

## Results

Medians over seeds 42, 43 and 44. Every run reached 1.70. Each time
column ends at the first evaluation at or below that loss. Final loss
and throughput cover the full 3,072,000 training characters.

| Size | Model | Final loss | Characters/s | Step to 1.70 | Warm seconds | Wall seconds |
|---|---|---:|---:|---:|---:|---:|
| Tiny | MoE | 1.63828 | 777,256 | 2,500 | 3.3883 | 7.0875 |
| Tiny | Active | 1.66592 | 1,186,226 | 2,600 | 2.2348 | 4.9174 |
| Tiny | Total | 1.64581 | 1,039,816 | 2,600 | 2.5680 | 5.3517 |
| Tiny | Wide | 1.61844 | 982,946 | 2,500 | 2.6054 | 5.1762 |
| Medium | MoE | 1.53044 | 332,134 | 500 | 4.6212 | 14.0484 |
| Medium | Active | 1.54119 | 672,796 | 600 | 2.6658 | 6.5891 |
| Medium | Total | 1.56725 | 180,161 | 700 | 11.9379 | 19.9302 |
| Medium | Wide | 1.64998 | 198,061 | 900 | 13.9791 | 21.8073 |

For a second target of 1.60, the medium MoE needed 17.65 wall seconds
(0.00490 GPU-hours). Active needed 7.80 seconds (0.00217 GPU-hours)
and Total needed 23.67 seconds (0.00657 GPU-hours). Wide missed this
target on all three seeds. The [validation curves](rtx4090.csv) include
every evaluation, so other thresholds can be checked.

The crossover is consistent with a fixed cost for routing. A separate
24-update CUDA profile at tiny size and seed 42 measured 694 microseconds
of GPU activity per MoE update, including about 99 microseconds in sorting
kernels. Active and Total took 330 and 461 microseconds of GPU activity.
With larger projections, sparse execution avoids more matrix work. All
experts still need gradient and optimizer storage, and the router adds
work compared with Active.

## Controls

Each model has three layers, separate input and output embeddings and
the same 65-character vocabulary. The MoE uses two shared experts and
selects six of 64 additional experts per token in layers two and three.

| Size | Model | Total parameters | Active per token | Width | Heads | SwiGLU hidden widths |
|---|---|---:|---:|---:|---:|---|
| Tiny | MoE | 1,350,208 | 281,152 | 64 | 4 | 352 first, 48 per expert |
| Tiny | Active | 279,104 | 279,104 | 64 | 4 | 352 first, 400 later |
| Tiny | Total | 1,348,160 | 1,348,160 | 64 | 4 | 352 first, 3,184 later |
| Tiny | Wide | 1,353,408 | 1,353,408 | 192 | 12 | 512 throughout |
| Medium | MoE | 78,852,608 | 16,134,656 | 512 | 4 | 2,736 first, 352 per expert |
| Medium | Active | 16,118,272 | 16,118,272 | 512 | 4 | 2,736 first, 2,832 later |
| Medium | Total | 78,836,224 | 78,836,224 | 512 | 4 | 2,736 first, 23,248 later |
| Medium | Wide | 78,951,936 | 78,951,936 | 1,536 | 12 | 3,648 throughout |

Active and Total change only the feed-forward paths in layers two and
three. They include the router in their budgets and round the dense
hidden width to a multiple of 16. Wide spends more of the total budget
on attention, preserving head dimension and dividing the initialization
standard deviation by the square root of three.

The split is 90% training and 10% held out, in document order. Each seed
chooses the same training batches and 16 fixed validation batches across
all four architectures at a given size. The auxiliary router loss is
excluded from validation. Three seeds give a useful check on variability,
especially for such short runs. A separate learning-rate search, more
training data or a different GPU could change the ranking.

| Size | Batch × context | Updates | Evaluation interval | Peak AdamW rate |
|---|---|---:|---:|---:|
| Tiny | 32 × 32 | 3,000 | 100 | 0.003 |
| Medium | 24 × 128 | 1,000 | 50 | 0.0006 |

Compare losses within a size. Context length and validation windows
change between sizes. Timing includes host batch generation, upload and
reading the loss on every update. The trainer reports three clocks.

- `wall_s` starts inside the trainer before dataset loading, weight
  initialization and compilation, and includes evaluation.
- `training_s` covers the updates, including compilation of the first.
- `steady_s` (warm seconds) excludes evaluation and the first update.
  Throughput uses the characters processed over that same interval.

A target is only observed at evaluation boundaries. The report takes
the median of each metric independently and leaves time fields blank
when any seed misses the target.

## Reproduce

Inspect the recorded data with Python 3.10 or later.

```sh
bench=benchmarks/deepseek_moe
python3 "$bench/sweep.py" report "$bench/rtx4090.csv"
python3 "$bench/sweep.py" report "$bench/rtx4090.csv" --target 1.60
```

To run all 24 processes, configure a CUDA build as in the example
and choose a fresh log directory. The script warms the dataset cache
before timing. It uses Bfloat16 projections, cuDNN fused attention,
unpadded grouped expert products and Float32 AdamW. It sets
`XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`, `OMP_NUM_THREADS=4`
and `OPENBLAS_NUM_THREADS=1`. The recorded runs used CUDA PJRT 0.119
and cuDNN 9.29 on a shared host with exclusive access to the measured
GPU during each run. Host load and compiler autotuning can affect times.

```sh
opam exec -- dune build example/deepseek_moe/train.exe
opam exec -- python3 "$bench/sweep.py" run /tmp/fox-moe-runs
python3 "$bench/sweep.py" collect /tmp/fox-moe-runs > /tmp/fox-moe.csv
python3 "$bench/sweep.py" report /tmp/fox-moe.csv
```
