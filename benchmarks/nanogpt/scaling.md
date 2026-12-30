# Scaling GPT-2 training on B300s

We trained the 124M model on two and four GPUs. Each run used a single
host. Fox uses either one process controlling all GPUs or one process
per GPU. Both replicate the weights and AdamW state. Each replica
accumulates gradients locally, then the
replicas average them before clipping and updating the weights. llm.c
uses one process per GPU with its distributed optimizer disabled.

## Training throughput

Each rate is the median over five independent launches. The speedup is
relative to the same trainer on one GPU in that experiment. Compare rates
within a window count. A window contains 1,024 tokens. The total number
of tokens per update stays fixed as we increase the number of GPUs.

| Windows per GPU | Tokens per update | Microbatches, 1 GPU | 2 GPUs | 4 GPUs |
|---:|---:|---:|---:|---:|
| 12 | 491,520 | 40 | 20 | 10 |
| 64 | 524,288 | 8 | 4 | 2 |

### 2 GPUs

| Windows per GPU | Trainer | Updates 21–60, tokens/s | Trial range | Speedup |
|---:|:---|---:|---:|---:|
| 12 | Fox, one GPU | 958,335 | 957,803–959,628 | 1.00× |
| 12 | Fox, one process | 1,835,235 | 1,832,497–1,847,229 | 1.92× |
| 12 | Fox, one process per GPU | 1,851,527 | 1,844,390–1,855,627 | 1.93× |
| 12 | llm.c, one GPU | 958,299 | 958,054–958,791 | 1.00× |
| 12 | llm.c, one process per GPU | 1,863,055 | 1,858,940–1,868,645 | 1.94× |
| 64 | Fox, one GPU | 1,015,741 | 1,015,644–1,017,813 | 1.00× |
| 64 | Fox, one process | 1,932,896 | 1,927,748–1,934,521 | 1.90× |
| 64 | Fox, one process per GPU | 1,956,450 | 1,953,675–1,957,301 | 1.93× |
| 64 | llm.c, one GPU | 1,077,395 | 1,076,290–1,078,041 | 1.00× |
| 64 | llm.c, one process per GPU | 2,090,690 | 2,087,057–2,091,340 | 1.94× |

With one process per GPU, Fox attained 96%–97% of ideal two-device
scaling. At 12 windows the two trainers were within 0.01% on a single
GPU and Fox trailed llm.c by 0.6% on two. At 64 windows Fox trailed by
5.7% on one GPU and 6.4% on two. Most of the gap at that size was
already present before communication.

[All 50 trials](scaling-2.csv) include the two clocks and validation
losses at steps 0, 20, 40 and 60.

### 4 GPUs

| Windows per GPU | Trainer | Updates 21–60, tokens/s | Trial range | Speedup |
|---:|:---|---:|---:|---:|
| 12 | Fox, one GPU | 953,772 | 952,113–957,120 | 1.00× |
| 12 | Fox, one process | 2,698,213 | 2,561,790–2,756,021 | 2.83× |
| 12 | Fox, one process per GPU | 3,664,096 | 3,644,971–3,674,450 | 3.84× |
| 12 | llm.c, one GPU | 958,059 | 956,940–959,226 | 1.00× |
| 12 | llm.c, one process per GPU | 3,714,652 | 3,707,773–3,723,023 | 3.88× |
| 64 | Fox, one GPU | 1,013,380 | 1,012,621–1,013,813 | 1.00× |
| 64 | Fox, one process | 3,639,714 | 3,626,272–3,649,087 | 3.59× |
| 64 | Fox, one process per GPU | 3,868,111 | 3,853,835–3,875,214 | 3.82× |
| 64 | llm.c, one GPU | 1,078,496 | 1,077,559–1,079,822 | 1.00× |
| 64 | llm.c, one process per GPU | 4,165,661 | 4,160,999–4,166,100 | 3.86× |

With one process per GPU, Fox reached 95%–96% of ideal scaling.
At 12 windows it trailed llm.c by 0.4% on one GPU and 1.4% on four.
At 64 windows the gaps were 6.0% and 7.1%.

Launching one process per GPU improved Fox throughput over a single
process by 35.8% at 12 windows and 6.3% at 64. The smaller microbatch
requires ten executions per update instead of two. Comparing paired
trials, the extra time in the single-process run was 48.1 ms and
8.6 ms per update respectively, or about 4–5 ms per microbatch.
These rates alone cannot identify the cause. The runs with four GPUs
also span two CPU sockets.

[All 50 four-GPU trials](scaling-4.csv) include single-GPU controls on
the same host.

## Measurement

We used [Fox at fb22d0e](https://github.com/mt-caret/fox/tree/fb22d0e793963101ae430959480a8d2ef0f58943)
with exact GELU and [llm.c at f1e2ace](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a)
with fused approximate GELU in both passes (`-ge 2`). Both used BF16
matrix products, cuDNN attention and the same OpenWebText files. The
[single-GPU comparison](llmc.md#what-differs) details the remaining
differences in precision, sampling, model and loss.

Each trial starts a fresh trainer and runs 60 updates. We rotate the
five configurations through every position and alternate the order of
the window counts. Each experiment starts with an empty CUDA driver
cache shared across all trials. We exclude startup, evaluation and
the first 20 updates. Training time includes gradient accumulation,
synchronization, clipping and weight updates.

The [timing code](llmc.py) divides the token count for updates 21–60 by
the sum of the reported training times. It also measures both intervals
between validations with a separate monotonic clock. For llm.c we use
raw CUDA event times from rank zero. For Fox we take the difference
between cumulative training times at updates 60 and 20. Neither clock
uses a moving average.

Across both experiments, the two clocks agreed within 0.06% in all
100 runs. At update 60, validation loss ranged from 8.708 to 8.728
for Fox and from 8.706 to 8.774 for llm.c.

These runs test training throughput. Changing the replica count can
change the sampled windows and the order of floating-point reductions.
Sixty updates cannot establish convergence.

## Reproduce

Both experiments used NVIDIA B300 SXM6 AC devices connected by NVLink
on Intel Xeon 6740P hosts. Each GPU had a 1,100 W power limit. We used
driver 595.91.07, CUDA 12.9.1, cuBLAS 12.9.1.4, cuDNN 9.29.0.40 and
NCCL 2.30.7.

- The two-GPU experiment used two GPUs on NUMA node 0. We launched
  each trial with `taskset` on eight physical CPU cores on that node.
- The four-GPU experiment used two GPUs on each NUMA node. Each launch,
  including the single-GPU controls, requested the same 32 physical cores,
  16 per node.

The launch mask describes the initial affinity. A runtime can change
the affinity of its own threads. On a separate run we saw PJRT execution
threads running outside that mask.

Choose cores near your GPUs using `nvidia-smi topo -m` and `lscpu`.

Follow the [single-GPU setup](llmc.md#reproduce) through building
the two trainers, using Fox at the revision above. Include
[`openxla-run` on PATH](../../example/gpt/nanogpt/README.md#train-on-several-gpus).
The GPU plugin must include NCCL. With the NCCL headers and libraries
on your build and runtime paths, save the single-GPU binary and build
a second llm.c binary for multiple processes. The [launcher](llmc-workers)
uses Bash 5.1 or newer and the trainer's filesystem rendezvous.

```bash
set -eu
cp "$work/llm.c/train_gpt2cu" "$work/single"
make -B -C "$work/llm.c" train_gpt2cu USE_CUDNN=1 PRECISION=BF16 \
  PFLAGS=-DMULTI_GPU 'NVCC_LDLIBS=-lnvrtc -l:libnccl.so.2' GPU_COMPUTE_CAPABILITY=103

export CUDA_VISIBLE_DEVICES=0,1
taskset -c 27,28,29,32,35,36,37,38 python3 benchmarks/nanogpt/scaling.py \
  --replicas 2 --fox _build/default/example/gpt/nanogpt/run/train.exe \
  --llmc "$work/single" --llmc-multi "$work/llm.c/train_gpt2cu" \
  --corpus "$corpus" --output "$work/scale-2"
```

The [runner](scaling.py) writes each command, log and `scaling.csv` under
a fresh output directory. For a shorter check append
`--batch-size 12 --trials 1`. For the four-GPU experiment set
`CUDA_VISIBLE_DEVICES=0,1,2,3`, `--replicas 4` and `--output "$work/scale-4"`.
We used CPU cores
`9,17,19,23,25,27,28,29,30,31,32,33,34,35,37,47,50,51,52,57,59,60,61,62,65,67,69,70,72,88,90,91`.
