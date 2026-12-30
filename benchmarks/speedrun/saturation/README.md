# FP8 saturation in the FineWeb decoder

One RTX 4090 ran both cases at Fox revision `2be449e`. Only the derivative
of the saturated MLP contraction input changed. The default stops that
derivative above 224. The earlier rule differentiates through the square,
even when the forward projection has clipped its input.

| Input derivative | Validation at 275 | At 300 | At 500 | Training seconds | Elapsed seconds | Warm tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| [Bounded](rtx4090-bounded.csv) | 4.8727 | 4.8304 | 4.5406 | 230.97 | 243.37 | 145,363 |
| [Straight-through](rtx4090-straight-through.csv) | 4.8955 | 9.0318 | 9.0094 | 228.32 | 241.49 | 147,080 |

The loss difference is the main result. One run per setting on a shared
machine cannot establish the cost of the derivative change. XLA retried
the initial device memory reservation in both runs. Both completed all
500 updates. Each optimized microbatch graph contained 75 native FP8
products and 72 Bfloat16 products.

## Reproduce the comparison

Run from the repository root with the CUDA adapter configured and the
first FineWeb training shard and validation shard cached. The runs used
CUDA 12.9, cuDNN 9.29 and driver 595.91.07. Set `XDG_CACHE_HOME` to the
same cache for both processes. Adjust the GPU index and CPU affinity to
the host. The original run used the default Dune profile.

```bash
dune build example/gpt/speedrun/train.exe
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
dump=$(mktemp -d)
run_decoder () {
  local name=$1
  shift
  mkdir -p "$dump/$name"
  XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_dump_to=$dump/$name --xla_dump_hlo_as_text --xla_dump_hlo_module_re=pmap_scan" \
    taskset -c 12,28,44,60 _build/default/example/gpt/speedrun/train.exe \
      -cuda -batch 8 -accumulation 8 -context 1024 \
      -steps 500 -schedule-steps 3300 -gap 25 -validation 8 -shards 1 -seed 1337 \
      -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full "$@"
}
run_decoder bounded
run_decoder straight-through -fp8-unbounded-down
```

## Reading the curves

Each update consumed 65,536 consecutive targets. Validation scored the
same first 65,536 held-out targets before training and every 25 updates.
Both losses are in nats per token. The training loss is for the indicated
update. Validation follows that update. Blank fields indicate values
that were unmeasured or undefined.

Training seconds include input preparation, compilation, optimization
and waiting for each loss. Elapsed seconds also include setup and
validation. Both times and the training token count are cumulative.
Interval throughput covers updates since the previous training log.
Warm throughput divides tokens since update 1 by training seconds since
update 1, excluding the first compilation and all validation.
