# When does batching help nanoGPT?

On a B300, processing five validation batches at once saved 16 seconds on
Shakespeare with ten updates per call.
Putting the accumulation loop on the device had little effect on GPT-2.
These are medians over four fresh processes for each row.

## Shakespeare

| Trainer | Training tokens/s | Seconds to step 1,750 | Seconds to step 5,000 | Best validation loss | Runs ≤ 1.4697 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fox | 4,786,680 | 43.42 | 67.63 | 1.4600 | 4/4 |
| Fox, ten updates per call | 4,371,658 | 43.85 | 69.65 | 1.4666 | 4/4 |
| Same, five batches per evaluation call | 4,452,910 | 37.34 | 53.54 | 1.4690 | 3/4 |
| nanoGPT with `torch.compile` | 2,034,832 | 72.56 | 115.38 | 1.4668 | 4/4 |

Each evaluation samples 200 training and 200 validation batches. Grouping
them reduces 400 forward calls to 80 per evaluation. This matters when we
run that evaluation 21 times in a 5,000-step job. Ten updates per call
alone slowed training on this machine. Keep the number of updates per
call separate from the number of batches per evaluation.

Training rates cover updates 251–5,000. The two elapsed times start at
trainer setup and include compilation and evaluation. Use the fixed
milestone at 1,750 to keep all runs in the comparison. It is the first
evaluation by which all four compiled nanoGPT runs reached the target. One grouped
run missed it altogether. See the [individual trials](shakespeare.csv)
and [all validation measurements](validation.csv). The fixed seed controls
the input stream. Dropout and reduction order can still vary.

## GPT-2 on OpenWebText

At 12 sequences per microbatch and 40 accumulation steps, each update
processes 491,520 tokens. Fox led compiled nanoGPT by 13.4% and the
faster llm.c setting by 4.9% on updates 21–60. Including startup and
evaluation, llm.c finished the whole short job first.

| Trainer | Training tokens/s | Whole process, seconds | Validation loss at step 60 |
| --- | ---: | ---: | ---: |
| Fox | 1,013,217 | 75.28 | 8.7126 |
| llm.c `-ge 1` | 965,851 | 52.13 | 8.7059 |
| llm.c `-ge 2` | 956,723 | 53.25 | 8.7060 |
| nanoGPT with `torch.compile` | 893,519 | 102.90 | 8.7844 |

All [16 runs](gpt2.csv) were still warming up the learning rate.
The trainers differ in sampling, padding and initialization, as in
the [earlier comparison](../llmc.md#what-differs). These losses check
that training works. A throughput lead at this microbatch size does
not predict a lower cost to reach a given loss or a lead at all sizes.

In a [separate paired comparison](accumulation.csv) we timed updates
11–30. At 12 × 40, moving the loop onto the device changed throughput
from 1,015,535 to 1,011,627 tokens/s. At 64 × 8 it changed from
1,081,383 to 1,073,920. The loop reduces host dispatches and needs a
stacked buffer of windows. Neither difference reached 1% of the original
rate here.

## Reproduce

Use the [reference runner](../README.md#run-the-reference), the
[llm.c build](../llmc.md) and the [same corpus and Fox setup](../throughput.md#reproduce).
The runs used one 1,100 W B300 SXM6 AC with driver 580.196.07 and 16 local
CPU cores. Fox used CUDA 12.9.1 and cuDNN 9.29. Python 3.12.3 ran PyTorch
2.16.0+cu132. Each group rotated the order so every trainer ran once
in each position. The accumulation comparison interleaved additional
builds and reused tuning data. The two cross-framework comparisons used
fresh CUDA, Inductor and Triton caches per process.

Use the release build of `example/gpt/nanogpt/run/train.exe` with
`-cuda -fused-attention -fused-layer-norm` and seed 1337. Fox used the
training code of 0475c0c on GPT-2 and 677357e on Shakespeare. Later
changes through eaf3b11 only add test coverage and documentation to
those paths. The original accumulation loop is at 340d61c.

- For Shakespeare, set `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`.
  Pass `-steps 5000 -batch-size 64 -gradient-accumulation-steps 1
  -eval-interval 250 -eval-iters 200 -log-interval 10 -checkpoint FILE`.
  Add `-updates-per-call 10` for the loop, then `-eval-batches-per-call 5`
  for grouped evaluation. Use a separate destination for each run.
- For GPT-2, unset `XLA_FLAGS` and add `-openwebtext DIR -online-loss
  -steps 60 -batch-size 12 -gradient-accumulation-steps 40
  -eval-interval 20 -eval-iters 3 -log-interval 2`. Run llm.c with
  `-r 0` and either `-ge 1` or `-ge 2`. In the accumulation test,
  use 30 steps, evaluate every 10 and also try 64 × 8.
- Use the same batch sizes, intervals, counts and logging frequency with
  the compiled reference. For each trainer, divide the tokens after
  the first evaluation interval by the corresponding training seconds.
  The `outside_s` field includes the entire process lifetime. Page
  caches, drivers and the availability of CPU cores can affect cold runs.
