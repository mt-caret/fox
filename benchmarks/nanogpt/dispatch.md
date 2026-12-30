# How to dispatch GPT-2 updates on four B300s

Two Fox processes, each driving two GPUs, processed **3.751 million tokens/s**.
One process per GPU was within 0.3%. Both used the original host
accumulation loop. The two-process median was 3.6% above the faster
llm.c setting at this batch size. Moving the loop onto the device slowed
Fox in every worker configuration tested.

| Trainer | Processes | Accumulation | PJRT launch thread per GPU | Training tokens/s | GPU-hours per billion tokens |
| --- | ---: | --- | --- | ---: | ---: |
| Fox | 1 | Host | No | 3,685,208 | 0.3015 |
| Fox | 1 | Host | Yes | 3,681,120 | 0.3018 |
| Fox | 1 | Device | No | 3,550,000 | 0.3130 |
| Fox | 1 | Device | Yes | 3,530,529 | 0.3147 |
| Fox | 2 | Host | No | 3,750,602 | 0.2962 |
| Fox | 2 | Device | No | 3,641,880 | 0.3051 |
| Fox | 4 | Host | No | 3,740,002 | 0.2971 |
| Fox | 4 | Device | No | 3,673,968 | 0.3024 |
| llm.c `-ge 1` | 4 | Host | — | 3,537,661 | 0.3141 |
| llm.c `-ge 2` | 4 | Host | — | 3,618,541 | 0.3071 |

Each row reports the median over fresh launches. The GPU-hour
column extrapolates only the measured training window. It multiplies
the time for one billion targets by four and excludes compilation and
evaluation. The [raw timings and losses](dispatch.csv) also include
rates from observing stdout from the parent process.

## What changed

Each optimizer update covers 491,520 OpenWebText targets. Each GPU sees
12 sequences of length 1,024 on each of ten passes. Fox selects one of two
loops for those passes.

- `host` dispatches one compiled pass at a time from OCaml. It uses
  [340d61c](https://github.com/mt-caret/fox/tree/340d61c5f37281cfd5b0a065ebf1f5a6824cad91).
- `scan` uses [0475c0c](https://github.com/mt-caret/fox/tree/0475c0cbe978e942012fabc3ab106b154778557b)
  to pass stacked windows to one compiled accumulation loop. This removes
  host dispatches while adding work to prepare the input and giving XLA
  a different graph to optimize.

With one process, enabling a PJRT thread per GPU changed the median by
less than 1% for either loop. Switching the accumulation loop changed
throughput more. A four-process job gives each GPU a worker. A two-process
job assigns GPUs 0 and 1 to the first worker, and 2 and 3 to the second.
Each pair is local to one NUMA node. PJRT manages device execution within
each worker process.

## Timing and limitations

Every trainer ran 60 updates with validation every 20. Measure updates
21–60, excluding validation. Fox uses its training clock, llm.c sums
per-step CUDA times. See [training differences](llmc.md#what-differs) for
precisions, sampling and the two GELU implementations. Both trainers
improved validation loss in every trial. The first 60 steps are still
in the learning-rate warmup.

We ran four trials per Fox configuration and three per llm.c setting. Each group rotated the order of its variants.
Groups ran successively on the same host. Their order was one process,
four processes, llm.c, then two processes. Small differences between
groups can reflect other activity on the host. One CUDA driver cache
served the whole experiment, with one XLA tuning cache per Fox group.

## Reproduce

The node had four 1,100 W NVIDIA B300 SXM6 AC GPUs connected by NVLink,
driver 595.112.13, CUDA 12.9.1, cuDNN 9.29 and Intel Xeon 6787P CPUs. NCCL
could not bind NVLink SHARP multicast memory on this host. We set
`NCCL_NVLS_ENABLE=0` for **every** timed run, including llm.c.

Build the [multi-process llm.c trainer](scaling.md#reproduce) and use
the same OpenWebText files. Set `work` to a writable absolute path and
`cores` to 16 physical cores near each pair of GPUs. This initial affinity
does not constrain every thread PJRT creates. Use the [OpenXLA revision](https://github.com/mt-caret/ocaml-openxla/tree/776b3a266c9e6cc74b54a758ab83a6fb49064330)
pinned by both Fox executables. Put the CUDA libraries
and `openxla-run` on the paths described in the [setup](scaling.md#reproduce).

```bash
set -eu
for revision in 340d61c 0475c0c
do
  git worktree add --detach "$work/$revision" "$revision"
  (cd "$work/$revision" && opam exec -- dune build --profile release \
    example/gpt/nanogpt/run/train.exe)
done
export CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_NVLS_ENABLE=0
train=_build/default/example/gpt/nanogpt/run/train.exe
taskset -c "$cores" python3 benchmarks/nanogpt/dispatch.py \
  --host "$work/340d61c/$train" --scan "$work/0475c0c/$train" \
  --llmc-multi "$work/llm.c/train_gpt2cu" \
  --corpus "$corpus" --output "$work/dispatch"
```

Pass `--group local --trials 1` for just one pass through the four
single-process configurations. Each trial saves its command and output.
