# Training nanoGPT on one B300

Compared with [nanoGPT at 3adf61e](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291)
using `torch.compile`, Fox processed **43.4% more training tokens per second**
on Tiny Shakespeare. On the 124M GPT-2 model at the original microbatch
size, Fox processed **10.9% more tokens per second**. That run covers
60 updates on one OpenWebText shard.

The table gives medians over three fresh processes with seed 1337.
[Every evaluation](b300.csv) includes losses and cumulative training and
wall times. Upstream uses `torch.compile` on the model, scaled dot product
attention and fused AdamW. Its training loop and optimizer calls stay in
Python. Fox stages the update, including AdamW, with the optional CUDA
kernels below and default XLA settings. The comparison covers the two
training programs as a whole.

| Workload | Fox tokens/s | nanoGPT tokens/s | Fox vs nanoGPT |
| --- | ---: | ---: | ---: |
| Shakespeare, 64 × 256 | 4,831,987 | 3,369,468 | +43.4% |
| GPT-2, 12 × 1,024 × 40 | 990,330 | 892,595 | +10.9% |
| GPT-2, 24 × 1,024 × 20 | 1,019,146 | 948,757 | +7.4% |
| GPT-2, 40 × 1,024 × 12 | 1,028,213 | 972,391 | +5.7% |

The three main reference trials ran before the optimized Fox trials. We repeated
each reference workload once afterward on the same B300 as a
[check for drift](recheck.csv). That fourth run stayed within 1.09% of
the earlier median on every workload. In each row, the slowest optimized
Fox run exceeded the fastest of the four reference runs. The smallest
margin was 5.16% at batch 40. The fourth trial is excluded from the medians.

All three GPT-2 settings process 491,520 tokens per update. Going from
12 to 24 windows per microbatch changed throughput by +2.9% for Fox
and +6.3% for PyTorch. Going from 24 to 40 changed it by +0.9% and
+2.5% respectively. With 50,304 vocabulary entries, 40 was the largest
microbatch that divided 480 windows evenly and fit the signed 32-bit
offsets used for these runs. It produced 2,060,451,840 logits. The online
loss kernel now uses 64-bit row offsets.

## Does it learn?

The Shakespeare target is [nanoGPT’s reported validation loss of 1.4697](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291#quick-start).
We report the first evaluation at or below the target and its step in
parentheses. Times include setup, compilation, evaluation and earlier
checkpoint writes. All nine trials in this table reached the target.

| Implementation | Best validation losses | Time to 1.4697 by trial | Median to step 1,750 | Median to step 5,000 |
| --- | --- | --- | ---: | ---: |
| Fox | 1.46952, 1.46443, 1.46248 | 44.13 s (1,750), 42.45 s (1,500), 43.21 s (1,500) | 44.40 s | 64.56 s |
| nanoGPT | 1.46571, 1.46111, 1.46824 | 43.58 s (1,750), 42.99 s (1,750), 43.68 s (1,750) | 43.58 s | 70.83 s |
| Fox, Triton GEMMs off | 1.46454, 1.46293, 1.45916 | 28.03 s (1,500), 30.10 s (1,750), 30.44 s (1,750) | 30.10 s | 51.08 s |

The median time to reach 1.4697 was **43.21 seconds for Fox** and **43.58
seconds for nanoGPT**. In this workload, compilation and evaluation account
for much of the time to the first qualifying validation. With [Triton
matrix multiplications disabled](#shorter-startup-on-shakespeare) in XLA,
Fox took **30.10 seconds**.

The fourth nanoGPT run used to check for drift missed the target. Its
best validation loss was 1.47102 at step 1,750.
The two trainers draw different windows and dropout masks. Repeated runs
can also differ because GPU kernels round differently. Three runs give
little information about the probability of reaching a particular loss.

At Shakespeare’s requested 20% attention dropout, we probed the first 64
key positions across 256 query positions. On the B300, cuDNN 9.22 dropped
18.75% of sampled visible entries. With 9.29 this increased to 19.93%,
close to PyTorch Flash Attention. Both cuDNN versions scaled surviving
weights by 1.25. We reran all fused Fox trials with 9.29. GPT-2 disables
dropout.

For GPT-2 we used [one OpenWebText shard](../../example/gpt/nanogpt/data/README.md#smaller-throughput-trial),
with 111,993,191 training tokens and 1,164,533 held out. Each run sampled
29,491,200 training tokens during the original 2,000-update warmup.
At batch 12, median validation loss went from 10.96 to 8.71 for Fox
and from 10.99 to 8.78 for nanoGPT. Each estimate used just three
batches. A converged OpenWebText loss would require a separate experiment.

### Checking the checkpoints

On the B300 the three Fox Shakespeare checkpoints and a separate GPT-2
checkpoint reproduced their saved train and validation losses to eight
decimal places. Reloading the third Shakespeare checkpoint at step 1,750
on an RTX 4090 gave 1.46246603, compared with 1.46247810 on the B300.
The evaluation reuses the same windows. Kernels can round differently
on different GPUs.

See [how to evaluate a saved model](../../example/gpt/nanogpt/README.md#check-the-saved-model).

## Shorter startup on Shakespeare

We also tried disabling XLA’s Triton matrix multiplications. This leaves
the custom normalization kernels enabled. With the shell variables from
[Reproduce](#reproduce), run the same trainer as follows.

```bash
fresh_run
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  "${fox[@]}" -log-interval 10 -checkpoint "$run/best.fox" > "$run/fox.log"
```

In [three additional Shakespeare trials](tuning.csv), median wall time
through step 250 changed from 32.71 to 17.84 seconds. Warm throughput
was 4,901,868 tokens/s (+1.4% relative to the default). The table above
includes all three trials and their times through step 5,000.

The effect depends on the model and GPU. A single GPT-2 run at batch 12
reached 994,047 tokens/s with this flag. A separate Shakespeare run with
`--xla_gpu_autotune_level=0` reached 615,129 tokens/s.

### Startup and the tuning cache

On the B300 the biggest change came **before the second update**.
Here are the times for the three trials above, in seconds. Each process
started with fresh caches. The initial evaluation includes setup and
compilation of the evaluation graph. The first update compiles the
training graph.

| XLA GEMMs | Trial | Through initial evaluation | First update | Sum |
| --- | ---: | ---: | ---: | ---: |
| Default | 1 | 15.301 | 15.856 | 31.157 |
| Default | 2 | 15.122 | 15.810 | 30.933 |
| Default | 3 | 15.320 | 15.912 | 31.232 |
| Triton off | 1 | 11.298 | 4.985 | 16.283 |
| Triton off | 2 | 11.469 | 4.799 | 16.268 |
| Triton off | 3 | 11.516 | 4.831 | 16.347 |

The median sum fell by 14.87 seconds. At the measured warm rates,
1,749 subsequent updates save about 0.09 seconds. For comparison,
switching off Triton GEMMs on the [earlier trainer](results.md)
reduced warm throughput by 11.3% on another B300.

XLA can generate and time several matrix multiplication kernels before
choosing one. The flag limits those choices. In separate optimized HLO
dumps of the Shakespeare update on an RTX 4090, all 75 matrix products
changed from Triton GEMM fusions to cuBLASLt calls. Both graphs retained
the same 26 explicit Triton normalization calls and 12 cuDNN attention
calls.

For repeated jobs with the same shapes, try [XLA's persisted autotuning
cache](https://openxla.org/xla/persisted_autotuning). It retains kernel
choices across processes. The new process still compiles its program.
Keep the cache private and use a fresh directory for each XLA build and
GPU model.

We ran [three pairs per setting](autotune.csv) on the RTX 4090. Each
process had fresh CUDA and Triton caches. Only the second process in
each pair could reuse XLA's tuning decisions. These shorter runs used
three evaluation batches per split and 500 updates. The table reports
medians. Warm rates cover updates 101–500.

| XLA GEMMs | Tuning cache | Initial evaluation + first update | Warm tokens/s |
| --- | --- | ---: | ---: |
| Default | Empty | 20.70 s | 1,207,013 |
| Default | Reused | 6.39 s | 1,205,172 |
| Triton off | Empty | 5.34 s | 1,167,037 |
| Triton off | Reused | 4.70 s | 1,164,508 |

To repeat a pair with the shell variables from [Reproduce](#reproduce),
run the following loop.

```bash
for extra in '' --xla_gpu_enable_triton_gemm=false
do
  cache=$(mktemp -d "$work/tuning.XXXXXXXX")
  for mode in empty reused
  do
    fresh_run
    XLA_FLAGS="--xla_autotune_cache_dir=$cache $extra" \
      "${fox[@]}" -eval-iters 3 -steps 500 -eval-interval 100 -log-interval 10 \
      > "$run/$mode.log"
  done
done
```

## Where the time went

The earlier Fox implementation delivered 3,172,443 tokens/s on Shakespeare
(-5.8% relative to the compiled reference). In a separate
[set of controls](controls.csv), compiled nanoGPT delivered 3,431,563
tokens/s. Switching to its explicit attention path cost 4.8%. Letting
PyTorch choose the AdamW implementation instead of requesting fused AdamW
cost 5.7%. Each control changed one thing at a time. We used three runs
each, shared compiler caches, 1,250 updates and three evaluation batches
per split every 250 steps. The primary comparison keeps both optimizations.

At batch 12, the original attention backward pass needed two matrices per
layer, both shaped 12 × 12 × 1,024 × 1,024. The shifted exponentials
occupied 576 MiB in Float32 and the probabilities occupied 288 MiB in BF16.
That adds up to 10.125 GiB across 12 layers.

cuDNN computes attention in tiles and reconstructs probabilities as needed.
Alongside the projections and output, it saves just one Float32 statistic
per query row, or 6.75 MiB across the model. These figures count the
logical tensors in the compiled graph. Actual traffic and peak allocation
depend on scheduling and buffer reuse.

The vocabulary projection is another source of large temporary arrays.
The sparse loss originally created a 2,358 MiB Float32 tensor per microbatch
to subtract one at each target index. Fox now compares indices as part of
the surrounding computation. The online normalizer saves one read of the
1,179 MiB BF16 logits by reducing the row maximum and shifted sum together.

| Cumulative Fox change at batch 12 | Training tokens/s | Milliseconds per update |
| --- | ---: | ---: |
| [Initial GPT-2 trainer](https://github.com/mt-caret/fox/pull/63) | 470,288 | 1,045.1 |
| [Fuse the single-index scatter into the loss gradient](https://github.com/mt-caret/fox/pull/64) | 487,408 | 1,008.4 |
| [Packed cuDNN attention](https://github.com/mt-caret/fox/pull/66) | 792,426 | 620.3 |
| [Write BF16 matrix products directly from the Float32 accumulator](https://github.com/mt-caret/fox/pull/67) | 871,214 | 564.2 |
| [Fuse layer normalization with the BF16 cast](https://github.com/mt-caret/fox/pull/68) | 967,900 | 507.8 |
| [Combine both softmax reductions in one pass](https://github.com/mt-caret/fox/pull/69) | 990,330 | 496.3 |

Intermediate versions ran once each. The last row gives the median of
three runs. Each measurement covers complete training updates and
includes changes in XLA code generation and kernel selection.

## What the timer counts

Divide the number of tokens in updates 251–5,000 or 21–60 by the difference
in cumulative training seconds at the two evaluation boundaries. This
excludes startup, compilation, evaluation and checkpoint writes. It includes
batch sampling, transfers, forward and backward passes, gradient accumulation,
clipping, AdamW and waiting for losses. Both implementations finish GPU work
before measuring the interval. The Fox clock stops before printing each
training report. The nanoGPT clock includes those prints.

For example, the first Fox run at batch 12 took 19.875 training seconds for
its last 40 updates. Dividing 40 × 491,520 tokens by the unrounded interval
gives 989,209 tokens/s. Wall time over the same interval, including
both evaluations and logging, was 19.933 seconds.

Both trainers log every 10 updates on Shakespeare and every two on GPT-2.
Shakespeare evaluates 200 batches per split every 250 steps and saves a
new best model. GPT-2 evaluates three per split every 20 updates. Only
nanoGPT writes checkpoints during the timed GPT-2 trials, so we compare
training time there. The reference runs one extra update after its final
evaluation. All measurements end at that evaluation.

## Reproduce

We used one NVIDIA B300 SXM6 AC with a 1,100 W power limit and driver
580.196.07. We ran one trainer at a time on the GPU and pinned each process
to four CPU cores on one NUMA node of an Intel Xeon 6776P. The [earlier measurements](results.md)
used a different machine. Compare implementations within the same table.

- Fox used an OxCaml 5.4 release build and [ocaml-openxla](https://github.com/mt-caret/ocaml-openxla/tree/15029d277f9d8c2d57370c1702b8f9fb4ab1577b)
  with CUDA 12.9.1 and cuDNN 9.29.0.40.
- nanoGPT used CPython 3.12.3, NumPy 2.6.0, PyTorch 2.16.0+cu132,
  Triton 3.9.0 and cuDNN 9.28.1.4. The [runner](reference.py) checks
  the pinned source hashes and observes the original training loop.
- Both use BF16 matrix products, Float32 parameters and AdamW state.
  The upstream model uses autocast. Fox casts the input and weight of
  each projection to BF16.

Follow the [Fox CUDA setup](../../README.md#device-values-and-cuda) and
[reference setup](README.md#run-the-reference). Use a fresh directory for
each process. Choose four cores near the GPU with `nvidia-smi topo -m`.
Here `work` contains the pinned nanoGPT checkout, `corpus` points to the
token files, and `ox` and `cuda_work` come from the CUDA setup. Run the
commands three times. To reduce the effect of drift, you can alternate
the order of the two trainers.

```bash
set -eu
unset NVIDIA_TF32_OVERRIDE XLA_FLAGS
export XDG_CACHE_HOME="$work/data"
mkdir -p "$XDG_CACHE_HOME/fox"
base=https://raw.githubusercontent.com/karpathy/char-rnn
rev=6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e
curl -fsSL "$base/$rev/data/tinyshakespeare/input.txt" -o "$XDG_CACHE_HOME/fox/tinyshakespeare.txt"

export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUDA_VISIBLE_DEVICES=0
fresh_run() {
  run=$(mktemp -d "$work/run.XXXXXXXX")
  echo "$run"
  export CUDA_CACHE_PATH="$run/cuda" TRITON_CACHE_DIR="$run/triton"
  export TORCHINDUCTOR_CACHE_DIR="$run/torch"
}
opam exec -- dune build --profile release example/gpt/nanogpt/run/train.exe
cores=0,16,32,48  # Replace with the four cores on your host.
fox=(taskset -c "$cores" "$ox/tools/with-cuda" "$cuda_work" opam exec --
     _build/default/example/gpt/nanogpt/run/train.exe -cuda -fused-attention -fused-layer-norm)
ref=(taskset -c "$cores" python -u benchmarks/nanogpt/reference.py "$work/nanoGPT")
fresh_run
"${fox[@]}" -log-interval 10 -checkpoint "$run/best.fox" > "$run/fox.log"
fresh_run
"${ref[@]}" --output "$run/upstream"

for batch in 12 24 40
do
  count=$((480 / batch))
  fresh_run
  "${fox[@]}" -openwebtext "$corpus" -online-loss -batch-size "$batch" \
    -gradient-accumulation-steps "$count" -steps 60 -eval-interval 20 \
    -eval-iters 3 -log-interval 2 > "$run/fox.log"
  fresh_run
  "${ref[@]}" --openwebtext "$corpus" --output "$run/upstream" --batch-size "$batch" \
    --gradient-accumulation-steps "$count" --steps 60 --eval-interval 20 \
    --eval-iters 3 --log-interval 2
done
```

To check the token files, these are the SHA-256 digests for the shard used
in the trials.

```text
72c6fb90bdb990b51c0a95caf29c61f56a2be37e87ac640054ef6e110d2e619f  train.bin
65e40208fc25c0c7f3dcac54c35fc6901ecc79eea168cede6249e111903f1afd  val.bin
```

Use [the summary script](README.md#read-the-results) on each group of
repeated runs. In the CSV, `original` is the baseline, `final` is the
optimized trainer and `torch` is the unmodified compiled reference.
