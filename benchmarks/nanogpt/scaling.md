# Scaling GPT-2 training on B300s

We trained the 124M model on one host. Fox uses either one process
controlling all GPUs or one process per GPU. Both use replicated weights
and AdamW state. Each replica accumulates gradients locally, then the
replicas average them before clipping and updating the weights. llm.c
uses one process per GPU with its distributed optimizer disabled.

## Training throughput

Each rate is the median over five independent launches. The speedup is
relative to the same trainer on one GPU on the same host. Compare rates
within a window count. For example, 12 windows per GPU means 40 local
microbatches on one GPU or 20 on each of two GPUs. Both process 491,520
tokens per optimizer update. At 64 windows we use 524,288 tokens instead,
with 8 or 4 microbatches respectively. A window contains 1,024 tokens.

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

The two clocks agreed within 0.03% for every run. At update 60,
validation loss ranged from 8.708 to 8.728 for Fox and from 8.706
to 8.774 for llm.c.

These runs test training throughput. Changing the replica count can
change the sampled windows and the order of floating-point reductions.
Sixty updates cannot establish convergence.

## Reproduce

The two GPUs were NVIDIA B300 SXM6 AC devices connected by NVLink,
both on NUMA node 0 of an Intel Xeon 6740P host. Each had a 1,100 W
power limit. We used driver 595.91.07, CUDA 12.9.1, cuBLAS 12.9.1.4,
cuDNN 9.29.0.40 and NCCL 2.30.7. Each launch used the same eight physical
cores. Choose cores near your GPUs using `nvidia-smi topo -m` and `lscpu`.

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
`--batch-size 12 --trials 1`. To run on more GPUs, adjust
`CUDA_VISIBLE_DEVICES` and `--replicas` together.
