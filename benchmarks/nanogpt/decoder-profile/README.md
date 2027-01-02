# Profiling the FineWeb decoder on one B300

Packing queries and keys increased throughput by **12.5%** over the BF16
baseline. Using FP8 for both the classifier and feed-forward layers gave
**14.5%** over the BF16 control in the FP8 build. These were separate
experiments. No run combined the two changes.

The [attention projection comparison](projections.md) combines them and
measures the additional effect of FP8 on the packed QKV and output matrices.

Each run trained the [12-block decoder](../../../example/gpt/speedrun/README.md)
for 50 updates using seed 1337. One update accumulated eight microbatches of
64 sequences × 1,024 tokens. That gives 26,214,400 training tokens in all.
Validation used the same 1,310,720 held-out tokens at updates 0, 25 and 50.
These short, single-seed runs measure early training speed. They cannot
establish convergence or rank final model quality.

## Results

Tokens/s uses the training clock between updates 25 and 50. Wall ms divides
that interval by 200 microbatches, including their share of data preparation
and optimizer updates. Elapsed time runs from entering the trainer to the
last validation, including data loading, compilation and all evaluations.
Each process had a fresh driver cache. **Scan GiB** is XLA's static allocation
estimate for the training scan. Device-wide peak usage can differ because
other executables, the allocator and library workspaces also consume memory.
Validation cross entropy is in nats per token.

| Run | Tokens/s | Wall ms | Elapsed s | Scan GiB | Val nats |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 827,225 | 79.22 | 76.50 | 48.78 | 5.45983 |
| Packed QKV | 930,533 | 70.43 | 58.92 | 48.73 | 5.46388 |
| Bounded loss | 878,664 | 74.59 | 74.24 | 36.45 | 5.45533 |
| FP8 control | 828,799 | 79.07 | 76.06 | 48.78 | 5.47772 |
| FP8 head | 892,347 | 73.44 | 67.09 | 48.65 | 5.46852 |
| FP8 head + MLP | 948,782 | 69.07 | 54.42 | 45.78 | 5.45241 |

## Where the kernels spend time

Each cell below gives mean summed kernel durations in milliseconds for one
microbatch across all twelve blocks. Different clocks and sampling windows
mean these totals need not equal wall time.

| Run | QK | QK grad | QKV bias | SDPA | Body GEMMs | RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 4.80 | 6.63 | 6.05 | 7.08 | 19.43 | 4.36 |
| Packed QKV | 2.71 | 2.70 | 0.74 | 7.32 | 20.23 | 4.54 |
| Bounded loss | 4.80 | 6.64 | 6.11 | 7.10 | 19.50 | 4.36 |
| FP8 control | 4.80 | 6.63 | 6.06 | 7.09 | 19.47 | 4.36 |
| FP8 head | 4.71 | 6.45 | 5.87 | 6.93 | 18.79 | 4.27 |
| FP8 head + MLP | 4.64 | 6.32 | 5.76 | 6.80 | 13.13 | 4.22 |

QK includes normalization, rotary position encoding, scaling and packing.
SDPA covers cuDNN attention including its backward pass. RMS covers the
residual-stream normalizations. Body GEMMs are the matrix products outside
the classifier.

In the BF16 graph, six XLA fusions each recompute the QK pullback for two
layers while forming partial bias sums of shape `[256,2304]`. The packed
graph takes partial sums of shape `[256,3,6,128]` directly from the new
backward kernel. The **bias reduction alone saved 5.31 ms** per microbatch.
Together the three QKV columns fell from 17.48 to 6.15 ms. Other kernels
ran slightly slower in the packed run, so the wall-time change was smaller.

| Run | Head GEMMs | Loss | Other head | Head total | Remaining kernels | All kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 8.12 | 3.94 | 8.03 | 20.08 | 6.95 | 75.38 |
| Packed QKV | 8.14 | 4.27 | 8.39 | 20.80 | 7.11 | 66.15 |
| Bounded loss | 8.12 | 5.95 | 1.08 | 15.15 | 6.95 | 70.63 |
| FP8 control | 8.12 | 3.94 | 8.03 | 20.10 | 6.95 | 75.46 |
| FP8 head | 4.25 | 3.89 | 8.16 | 16.30 | 6.89 | 70.22 |
| FP8 head + MLP | 4.22 | 3.81 | 8.11 | 16.14 | 9.41 | 66.43 |

The head comprises three matrix products, the sparse loss and other work
between the final normalization and its backward pass. **Head total** is
the sum of the preceding three columns. Remaining kernels include
feed-forward activations, casts, reductions and split-K helpers.
The loss kernel grew in the bounded-loss pilot because it absorbed the
smooth bound and its derivative. The head as a whole saved 4.93 ms and
the scan used 12.33 GiB less space. The optimized graph no longer needs a
`[65536,50304]` Float32 derivative buffer.

## Build differences

- **BF16** used Fox `88c2880`. **Packed QKV** used the private pilot
  `742720d`. The corresponding implementation at `a707e47` adds operand
  checks before lowering, tests and interface changes. The kernel sources,
  valid-input launch configuration and decoder computation are unchanged.
  These measurements used separate output buffers for the pullback.
- **Bounded loss** used a private implementation at `1a8ff98`. It applies
  the same 15-unit smooth bound in the sparse loss kernel and accumulates
  exponentials directly. The pilot flattens rows in the decoder itself.
  The forthcoming version at `cac33f6` uses `Fox_nn.linear` for the same
  products and passes raw BF16 logits to the supported
  `Fox_loss.Sparse.online_cross_entropy` API with `~soft_cap:15.`. Its
  kernel at `29b68c1` guards large magnitudes before squaring. Those guards
  change the generated code, so the pilot timings describe the earlier
  kernel only.
- **FP8 control**, **FP8 head** and **FP8 head + MLP** all used Fox
  `3b1c293` with a second OpenXLA build. The control used BF16. For the
  next run add `-fp8-head full`, then also add
  `-fp8-mlp full -fp8-dscale 64` for the last run. These settings round
  training operands and projection gradients to E4M3FN. Gradient scales
  are 256 for the head and 64 for the MLP, each multiplied by the local
  token count per update. Validation uses the full BF16 classifier.

The first three runs used the [OCaml OpenXLA](https://github.com/mt-caret/ocaml-openxla)
adapter at `cc22ee2` and the last three used `43379a3`. All six used the
CUDA plugin from `d323f93`. [The measurements](measurements.json) include
executable and adapter SHA-256 digests, training clocks, allocation sizes
and summed kernel times in nanoseconds. The digests identify the measured
binaries even for private pilots.

## Recompute or capture

To print all three tables from the recorded measurements, use Python 3.10+
from the checkout root. The script needs only the standard library.

```sh
profile=benchmarks/nanogpt/decoder-profile
python3 "$profile/summarize.py"
```

To capture a fresh BF16 run on Linux, set up the CUDA adapter and
[run the decoder](../../../example/gpt/speedrun/README.md) once to cache
the [FineWeb shards](../../../example/datasets/fineweb_hashes.ml). The data
come from `kjj0/fineweb10B-gpt2` at
`889765ea1f903759787add96995d81171b632d0c`, using shard 1 for training and
shard 0 for validation. The optional kernel collector below was tested
against CUPTI 13.0.85. Set `CUDA_HOME` to the toolkit prefix with the CUDA
and CUPTI headers in `include` and `libcupti.so.13` in `lib64`. Adjust the
library directory for installations using `lib`. Run the compiled executable
directly so the collector attaches to the trainer.

These comparisons use a single GPU. For a process driving several GPUs,
set `TRACE_FIRST_GPU_ONLY=1` to record only device 0. The trace format
does not distinguish devices.

Set `TRACE_COPIES=1` to record memory transfers alongside kernels.
The first three columns are the start and end timestamps in nanoseconds
and the stream ID. The last three are `K`, zero and the kernel name,
or `M`, the byte count and CUPTI's numeric copy kind. For example,
`M 4 2` denotes a four-byte device-to-host copy. A training loop that
reads one Float32 loss per update can use those copies to locate
update boundaries. Check their count and sort by timestamp first.
The decoder summary ignores these rows.

```sh
profile=benchmarks/nanogpt/decoder-profile
run=$(mktemp -d)
mkdir "$run/hlo" "$run/cache"
cc -std=c11 -O2 -fPIC -shared "$profile/collect.c" -I"$CUDA_HOME/include" \
  -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -l:libcupti.so.13 \
  -o "$run/collect.so"
dune build --profile release example/gpt/speedrun/train.exe
unset NVIDIA_TF32_OVERRIDE
flags="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
flags="$flags --xla_dump_to=$run/hlo --xla_dump_hlo_as_text"
CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_PATH="$run/cache" OCAMLRUNPARAM=b,s=1M \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  CUDA_INJECTION64_PATH="$run/collect.so" TRACE_OUT="$run/activities.tsv" \
  XLA_FLAGS="$flags --xla_dump_hlo_module_re=pmap_scan" \
  _build/default/example/gpt/speedrun/train.exe \
    -cuda -devices 1 -batch 64 -accumulation 8 -context 1024 \
    -steps 50 -schedule-steps 3300 -gap 25 -seed 1337 \
    -validation 20 -shards 1 -optimizer normuon12 -record-rates -bias \
    > "$run/run.log"
python3 "$profile/summarize.py" --capture "BF16=$run"
```

Pass multiple `NAME=DIRECTORY` arguments to compare runs. Add `--json` to
save the aggregate data. Each directory holds `run.log`, `activities.tsv`
and the optimized scan and memory reports under `hlo/`. An optional
`result.json` supplies the digests in `sha` and `adapter_sha`.

The extractor skips the first optimizer update and takes the intervals
between consecutive `sparse_loss` launches within each remaining update.
Each includes the backward pass of one microbatch and the forward pass of
the next. Fixed shapes give 49 × 7 = 343 such intervals. This excludes
optimizer steps, validation and inter-update gaps. The original traces
also included copies and memsets. The extractor reads only kernel rows.
It finds fusion names by their output shapes in the optimized HLO and
checks launch counts. Different XLA or cuDNN versions can change the
kernel layout. Investigate a failed count check before comparing results.
