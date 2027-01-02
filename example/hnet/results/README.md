# How much GPU time does byte compression save?

On short sequences in this experiment, the two ordinary byte Transformers
reached the same validation target sooner. H-Net compressed about six bytes
into each chunk at the end of training. The recurrent layers and boundary
selection still run on every byte. The smaller inner Transformer computations
did not recover that cost.

## Single B300, 32,768,000 predictions

Medians of three fresh processes per model. The target is the first recorded
validation result below 2 bits per byte. All twelve runs reached it. Wall time
includes setup, compilation and all eleven evaluations. The last column
excludes evaluation and the entire first update at each new shape.

| Run | Parameters | Final bits/byte ↓ | Seconds to target | Wall seconds | Training bytes/s after first uses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat, 11 layers | 19.67M | 1.657 | 41.4 | 64.7 | 866,735 |
| Flat, 10 narrow layers | 8.04M | 1.803 | 42.3 | 59.1 | 986,289 |
| H-Net, 160 slots with fallback | 19.69M | 1.820 | 88.6 | 125.9 | 529,526 |
| H-Net, multiples of 128 slots | 19.69M | 1.822 | 99.6 | 150.2 | 535,595 |

The two H-Net runs used 34% and 30% of available inner positions on
average, including padding. Bucketing brought the median time spent on
first uses up from 30.1 to 55.9 seconds. That figure includes compilation
and execution. Restricting the number of compiled shapes saved time even
though it increased padding.

[All runs](hnet.csv) include the actual fraction of full-context updates
and measured throughput. [Validation curves](hnet-curve.csv) include
every observation, with elapsed time measured from the start of the trainer.
Evaluations are 400 updates apart. Use the previous observation as the
other endpoint of a crossing interval. The target was chosen after collecting
the curves. The small held-out sample, short sequences and common learning
rate limit how far to generalize these numbers. No text tokenizer was used.

## Reproduction

Use [the data preparation instructions](../README.md#compare-with-a-byte-transformer)
and the code at [3bf89e4](https://github.com/mt-caret/fox/commit/3bf89e4ef7ac504c469b3bbb6ccab5c80ef0692f).
The 98,158,771-byte file is split at a document boundary. Each validation
pass scores 65,536 fixed targets from eight batches. Each seed controls
both initialization and training windows. Each variant sees the same
windows for a given seed. Validation always uses 512 positions.

Build once, then run each entry in a separate process on one GPU. Measurements
used a 1,100 W B300 SXM6 with driver 580.196.07 and 16 physical CPU cores.

```bash
dune build --profile release example/hnet/train.exe
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
run_model () {
  seed=$1
  shift
  _build/default/example/hnet/train.exe -cuda -profile medium \
    -data bytes.txt -split-byte 88327025 -context 512 -batch 16 \
    -bf16-products -fused-attention -learning-rate 0.0006 -steps 4000 \
    -eval-every 400 -log-every 250 -eval-batches 8 -seed "$seed" "$@"
}

run_model 1337 -model flat-narrow
run_model 1337 -model flat -layers 11
run_model 1337 -bucket 128
run_model 1337 -capacity 160
run_model 1338 -model flat -layers 11
run_model 1338 -capacity 160
run_model 1338 -model flat-narrow
run_model 1338 -bucket 128
run_model 1339 -capacity 160
run_model 1339 -bucket 128
run_model 1339 -model flat -layers 11
run_model 1339 -model flat-narrow
```

## Does packing the layers change the comparison?

It closes some of the gap. The fastest H-Net run to reach 2 bits per
byte still took 26 seconds longer than the 11-layer Transformer when
comparing medians. The packed runs accumulate metrics on the GPU and
store the weights for corresponding layers together. This reduces the
number of parameter arrays from 106 to 34. A second variant also uses
Bfloat16 products within each state-space block, keeping the recurrent
state in Float32.

| 160-slot H-Net | Final bits/byte | Seconds to target | Wall seconds | Seconds on first uses | Training bytes/s after first uses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1.820 | 88.6 | 125.9 | 30.1 | 529,526 |
| Packed | 1.825 | 67.8 | 96.9 | 16.9 | 685,351 |
| Packed with Bfloat16 block products | 1.822 | 72.5 | 100.5 | 16.9 | 718,641 |

[Each run](hprobe.csv) reached the target at the same evaluation,
after 1,600 updates. [The validation curves](hprobe-curve.csv) show
the preceding evaluation after 1,200. At the crossing, training
alone took 54.8, 36.1 and 35.2 seconds respectively. Setup and validation
varied enough to change the ordering of the two packed versions.
Only those two used the same executable. Their timings were interleaved
after the original four models had run. These results do not isolate
the effect of packing from changes to metric collection and gradients.

Use the same data, hardware and `run_model` function as above. Rebuild with
[the packed trainer](https://github.com/mt-caret/fox/commit/802e00a27eacfd8d75173269f33fb996d8ce55bf)
before running the following commands.

```bash
run_model 1337 -capacity 160
run_model 1337 -capacity 160 -bf16-ssd
run_model 1338 -capacity 160 -bf16-ssd
run_model 1338 -capacity 160
run_model 1339 -capacity 160
run_model 1339 -capacity 160 -bf16-ssd
```
