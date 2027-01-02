# Training CloverLM on eight B300s

The optimized Quartet II run trained **43,340 tokens/s per GPU**, up
56.6% from the initial 27,678. Bfloat16 reached 42,903. The 1% gap
between the two fastest versions is small compared with the uncertainty
of a single run. Bfloat16 compiled faster and had the lower validation
loss after 16 updates.

| Run | First update | Later tokens/s per GPU | Aggregate tokens/s | Final validation NLL | Collective GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bfloat16 | 13.5 s | 42,903 | 343,223 | 9.192 | 120.33 |
| Quartet II | 118.1 s | 27,678 | 221,426 | 9.361 | 119.98 |
| + EDEN kernel | 87.5 s | 36,940 | 295,519 | 9.368 | 119.94 |
| + Aligned products | 75.1 s | 37,464 | 299,708 | 9.367 | 119.76 |
| + Four-over-six kernel | 59.7 s | 43,340 | 346,718 | 9.304 | 94.37 |

The [per-run data](eight.csv) include an intermediate implementation
(`native`, 345,813 tokens/s) of the last change using an E4M3 conversion
instruction. The version in the table (`portable`) computes nearest-even
rounding with integer operations, including for subnormal inputs.

## What the numbers cover

Each process trained all 4,026,219,820 parameters for 16 updates on the
[small ClimbMix split](../../example/clover/data/README.md), with two
microbatches of 32 sequences of 1,024 tokens on each GPU. We evaluated
262,144 held-out targets before and after training, using each run's
training precision. All runs used seed 42, saved activations, Float32 master
weights, sharded Adam state and a synchronized loss at every step.

The first update includes compilation. Throughput covers updates 2–16,
including data preparation, the backward pass, collectives and the optimizer.
Training time excludes initialization and validation. We used one node
with eight NVIDIA B300 SXM6 AC GPUs, NVLink, a 1,100 W limit per GPU and
driver 620.70.10. Each run had a fresh process and CUDA cache.

The last column is the compiled scan's allocation in XLA memory space
`color_7`. Default memory stayed at 33.78 GiB per rank. Other live buffers
and runtime allocations also contribute to peak device memory.

This experiment checks the cost of each update. The full recipe runs for
590,000 updates. Inferring cost at equal quality would require longer
training and a common evaluation precision.

## Where the time went

We repeated selected runs with CUPTI tracing GPU 0. [timeline.csv](timeline.csv)
uses the copies of the training loss to delimit updates 2–16.
[groups.csv](groups.csv) reports kernel time and calls per update grouped
by name. The timestamps overlap across streams, so the sum of kernel times
can exceed wall time. The throughput table above uses separate, unprofiled runs.

* The original FP4 products were already fast. GPU 0 spent about 293 ms per
  update in block-scaled matrix products and 1,228 ms in reduction fusions.
  Moving EDEN rounding and four-over-six scale selection into tiled kernels
  reduced the latter to 188 ms. The two new kernels together took 351 ms.
  In the last change alone, the new scale kernel cost 125 ms and reduction
  fusions fell from 494 to 188 ms. Block-scaled products stayed near 301 ms.
* With aligned operands, cuDNN ran all 522 requested block-scaled products
  per scan. The initial scan sent 58 key and value projections to cuBLASLt.
  The 1,044 block-scaled launches in the trace cover two microbatches.
* The optimized run still spent 127 ms per update outside GPU 0 kernels
  and made 17,665 kernel calls. The Bfloat16 run made 4,424. Gaps in this
  trace can include synchronization, input and host work.

We also tried fusing the randomized Hadamard rotation into EDEN. That
experimental build (`rotation`) dropped to 230,250 aggregate tokens/s.
One generated fusion unpacking and transposing MLP data took 564 ms per
update instead of 24 ms. Its BF16 result changed from [14336,32768] to
[896,16,32768], even though the operands represented the same number of
elements. The optimized version above keeps the standalone rotations.

The Quartet baseline twice exited during startup with the collector
attached. Its diagnostic profile comes from a fresh run under GDB. The
trainer exited normally with all loss reads present. The debugger then
returned an error when asked for a backtrace of the exited process. We
have not established what caused the startup failures.

## Reproduce the public runs

Use the [four-GPU build and data instructions](README.md#reproduce)
and choose the trainer and adapter revisions below. Keep the same GPU
plugin. All these adapters use the same ABI.

| Directory | Fox | ocaml-openxla |
| --- | --- | --- |
| bf16, quartet | [dfbeb77](https://github.com/mt-caret/fox/commit/dfbeb77e30991a116265a6f0587a0857bc2ab016) | [43379a3](https://github.com/mt-caret/ocaml-openxla/commit/43379a3ca06ea461a5a8bab6bdb0b0cfc320aaf1) |
| eden | [74ab318](https://github.com/mt-caret/fox/commit/74ab3180d16301f4ae0dc1f3ba364335d68cc859) | 43379a3 |
| layout | 74ab318 | [f06b8b1](https://github.com/mt-caret/ocaml-openxla/commit/f06b8b1b160baef5e4b7c06947016d086900eb1d) |
| native | [0d431c4](https://github.com/mt-caret/fox/commit/0d431c4b666caad1ab30c99ead10fa442606cdb7) | f06b8b1 |
| portable | [0893b58](https://github.com/mt-caret/fox/commit/0893b583bb67ff6036ddea22cdb10f51fbd7573e) | f06b8b1 |

For example, with the last pair built and the library paths set, run
the following from the trainer checkout.

```sh
out=$(mktemp -d)/portable
mkdir -p "$out/cache" "$out/hlo"
dune build --profile release example/clover/run/train.exe
flags="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
flags="$flags --xla_dump_hlo_module_re=pmap_scan"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_CACHE_PATH="$out/cache" \
  XLA_FLAGS="$flags --xla_dump_to=$out/hlo --xla_dump_hlo_as_text" \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OCAMLRUNPARAM=b,s=1M \
  _build/default/example/clover/run/train.exe \
    -preset reference -data data/climbmix -devices 0,1,2,3,4,5,6,7 \
    -shard-optimizer -precision quartet -fused-attention -online-loss \
    -device-init -steps 16 -micro-batch-size 32 -memory-fraction 0.47 \
    >"$out/run.log" 2>&1
```

For the Bfloat16 control change `-precision` to `bfloat16`. To profile,
use a fresh directory and follow the
[collector instructions](https://github.com/mt-caret/fox/blob/8b31bc8e65bdbfabaaee5c5d26a5c53a78f5afcf/benchmarks/nanogpt/decoder-profile/README.md#L125-L156).
Set `TRACE_FIRST_GPU_ONLY=1`, `TRACE_COPIES=1`, `TRACE_OUT="$out/activities.tsv"`
and `CUDA_INJECTION64_PATH` to the collector path for the trainer process.
From this benchmark checkout run the extractor with Python 3.10 or newer.
It accepts multiple directories with distinct names.

```sh
python3 benchmarks/clover/capture.py "$out"
# With an activity trace
python3 benchmarks/clover/capture.py --timeline "$out"
python3 benchmarks/clover/capture.py --groups "$out"
```
