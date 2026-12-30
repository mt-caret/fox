# Training the 4B CloverLM model on B300s

The [eight-GPU follow-up](eight.md) looks at the cost of FP4 quantization
and measures the effects of three changes to the generated GPU code.

## Four GPUs

The fastest of these four short runs used **Bfloat16 and saved activations**.
It processed 43,227 training tokens/s per GPU. Quartet II used the same
model and processed 27,970. Both trained all 4,026,219,820 parameters.

Each row is one fresh process on the same four NVIDIA B300 SXM6 AC GPUs
with NVLink, a 1,100 W limit per GPU and driver 595.91.07. Each trained for
16 updates of 524,288 tokens, scoring the same 131,072 held-out targets
before and after. The runs use [Fox at a44f052](https://github.com/mt-caret/fox/tree/a44f05243a349c0756e24e873f909a9db750fca7),
the [reference configuration](../../example/clover/README.md) and the
[small ClimbMix split](../../example/clover/data/README.md#run-a-smaller-experiment-on-real-text).
Only 8,388,608 training targets are sampled in a run. The published training
schedule continues for 590,000 updates.

| Projections | Activations | First update | Updates 2–16, tokens/s/GPU | Validation loss, nats | Training GPU-hours |
| --- | --- | ---: | ---: | ---: | ---: |
| Bfloat16 | Recomputed | 41.5 s | 33,247 | 11.087 → 9.631 | 0.112 |
| Quartet II | Recomputed | 364.9 s | 21,927 | 11.080 → 9.217 | 0.505 |
| Bfloat16 | Saved | 39.6 s | 43,227 | 11.087 → 9.631 | 0.095 |
| Quartet II | Saved | 293.9 s | 27,970 | 11.080 → 9.203 | 0.405 |

All four runs share seed 42, four accumulated microbatches of 32 sequences
per GPU, 1,024 tokens per sequence, Float32 master weights and sharded Adam
state. Each run uses its training precision at validation. The precision
change affects the initial score too. This experiment measures throughput
and checks that training works. It cannot establish which recipe reaches
a downstream quality target first.

Training time counts compilation in the first update, data preparation for
each step and a synchronized loss. It excludes model initialization and
validation. [four.csv](four.csv) reports the two training intervals separately.
Elapsed process times in table order were 237, 600, 204 and 516 seconds.

## Where the memory goes

Saving activations increased steady throughput by 30% for Bfloat16 and
28% for Quartet. It required changing the split between XLA memory pools.
The original Bfloat16 attempt failed to allocate 120.33 GiB in the pool
for collective operations despite enough total device memory.

In this PJRT build, setting the ordinary pool's fraction also sets the
[share left for the collective allocator](https://github.com/openxla/xla/blob/25f63e49ed7293224653c586f8542d587f1db061/xla/pjrt/gpu/se_gpu_pjrt_client.cc#L1755-L1770).
A fraction of 0.84 left about 43 GiB for that allocator. A fraction of 0.47
left about 142 GiB. The compiled training scan assigned 37.53 GiB to default
memory in both cases and 120.33 GiB or 123.94 GiB to collective memory for
Bfloat16 or Quartet respectively. These compiler estimates concern one
executable. Other live buffers and the runtime also use device memory.

## Which products run in four bits?

The [compiled scans](compiled.csv) give a more detailed picture.

* Quartet asks XLA for 522 block-scaled products, one forward and two
  backward products for each of six projections in each of 29 layers.
  The optimized scan contains 464 cuDNN block-scaled calls. Each of the
  58 forward key and value projections instead has a cuBLASLt product
  with a Float32 result of shape [32768, 896].
* The stochastic backward pass adds 638 matrix products of output width
  128 for randomized Hadamard rotations. The tied embedding and output
  layer also use three conventional products.
* The Quartet scan has 9,252 HLO fusion instructions versus 1,381 for
  Bfloat16. A count of instructions cannot establish GPU time. The
  quantization, rotations and random draws all compete with the savings
  on the projections.

## Reproduce

[Build the CUDA plugin](../../README.md#device-values-and-cuda), set the
two OpenXLA library paths and [prepare the data](../../example/clover/data/README.md).
From the Fox root use a release build and a fresh output directory.

```sh
dune build --profile release example/clover/run/train.exe
trainer=_build/default/example/clover/run/train.exe
out=$(mktemp -d)
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
for storage in recompute save
do
  for precision in bfloat16 quartet
  do
    tag="$storage-$precision"
    export CUDA_CACHE_PATH="$out/$tag-cache"
    mkdir -p "$CUDA_CACHE_PATH"
    if [ "$storage" = recompute ]
    then
      set -- -remat -memory-fraction 0.84
    else
      set -- -memory-fraction 0.47
    fi
    XLA_FLAGS="$XLA_FLAGS --xla_dump_to=$out/$tag --xla_dump_hlo_as_text --xla_dump_hlo_module_re=pmap_scan" \
      "$trainer" -preset reference -data /tmp/clover-data -devices 0,1,2,3 \
        -precision "$precision" -fused-attention -online-loss -device-init \
        -shard-optimizer -steps 16 -micro-batch-size 32 "$@" >"$out/$tag.log"
  done
done
python3 benchmarks/clover/extract.py "$out"/recompute-*.log "$out"/save-*.log
python3 benchmarks/clover/compiled.py "$out"/save-bfloat16 "$out"/save-quartet
```

The recorded runs requested HLO dumps only when saving activations.
The HLO reader checks the shapes and call names emitted by this XLA
revision. A new compiler may produce a different breakdown.
