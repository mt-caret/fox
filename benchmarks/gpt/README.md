# GPU training benchmark

[reference.py](reference.py) runs the [Fox GPT](../../example/gpt/README.md)
training workload in JAX and PyTorch. Python is optional and stays outside
the Fox build and tests.

Run each command from the repository root in a separate process. Fox
fetches Tiny Shakespeare on first use. The Python runs read the same
cache or accept `--data PATH`.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
opam exec -- dune exec --profile release example/gpt/train.exe -- \
  -cuda -steps 1020 -benchmark -precision highest
python benchmarks/gpt/reference.py jax --precision highest --device-inputs
python benchmarks/gpt/reference.py torch --precision highest --device-inputs
```

To compare mixed precision, append `-bf16` to the Fox command and
`--bf16` to the Python commands. PyTorch's `torch` backend compiles
the entire update with `torch.compile(fullgraph=True)`. All three
implementations round both operands and the output of the four linear
projections in each block to Bfloat16. The attention products, tied
classifier, master weights and optimizer state stay in Float32.
PyTorch disables reduced-precision reduction for Bfloat16 products.

For pipelined throughput append `-pipeline` to the Fox command and
`--pipeline` to each Python command. Each loop submits the next step
before reading the previous scalar loss. It drains the warmup steps
before starting the clock and waits for the last update and loss before
stopping it. Pipelined runs report wall throughput only. Launch time
does not measure update latency.

To measure the cost of validating indices, repeat the Fox command with
`-no-check-indices`. This flag skips validation for the training update.
It is intended for inputs known to contain valid token IDs. In this
workload Fox can now prove that every ID in both slices is valid from
the maximum of the uploaded token window. Checked runs therefore need
only the loss download, even with the default checks enabled.

The three commands request `highest` float32 matrix product precision by
default. The explicit request matters because XLA can generate TF32 kernels
even when TF32 is disabled in NVIDIA libraries. The other settings, `default`
and `high`, can select different algorithms across backends. In particular,
`default` leaves PyTorch's own setting in place.

## What the timers include

The model has 10,666,368 float32 parameters, six blocks, six heads, width
384 and tied embeddings. Each step trains on eight 64-token windows with
input dropout at 0.1, global gradient clipping at 1 and AdamW at a fixed
learning rate of 0.0003. Weights and optimizer state stay on the GPU.

- **Upload** in blocking runs measures the time to prepare device buffers
  and wait for copies. The current step transfers five buffers holding
  eight 65-token windows, three Float32 optimizer scalars and one Int64
  dropout key. The historical three-buffer runs combined the optimizer
  scalars into a single upload.
- **Update** in blocking runs measures the forward pass, backward pass and
  optimizer update. It includes framework dispatch, synchronization and
  Fox's index checks. Combined time covers upload and update together.
  Each timing has its own median.
- **End-to-end throughput** counts 512,000 tokens over the continuous wall time
  of steps 21–1,020. It includes sampling, mask generation, transfers, updates,
  reading each scalar loss and releasing inputs. It excludes initialization,
  warmup, validation and checkpointing.

Fox enables `Transfers.create ~measure_uploads:true ()` for the blocking
benchmark. Upload time measures argument buffer preparation and the wait
for new uploads. Update time is the remainder of the call, including
packing and dispatch. Training without profiling skips the upload wait.

The commands above generate the 196,608-element dropout mask on the GPU
using SplitMix64. Fox and the Python references use different seeds for
each step and different initial weights. Compare their loss trends as a
sanity check. For the old Python path, omit `--device-inputs` to send six
tensors including a host-generated mask.

The first update is reported separately. It can include compilation and
benefit from existing compiler caches.

## Matched runs on an RTX 4090

Each row reports the median of three fresh processes, rotating the run order
on one shared GPU. Each process warmed up for 20 steps and measured 1,000.
All runs used highest Float32 matmul precision. [All 39 runs](rtx4090-pipeline.csv)
include loss and elapsed time.

The first three columns measure blocking calls in milliseconds. Both throughput
columns use end-to-end wall time.

| Backend | Upload | Update | Combined | Blocking tokens/s | Pipelined tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fox | 0.217 | 2.812 | 3.031 | 154,307 | 225,806 |
| JAX 0.12.2 | 0.510 | 2.559 | 3.057 | 146,027 | 235,998 |
| PyTorch 2.16.0, compiled | 0.068 | 2.828 | 2.898 | 161,824 | 167,846 |
| PyTorch 2.16.0, eager equations | 0.094 | 23.933 | 24.029 | 22,142 | 22,375 |

Compiled PyTorch had the highest median blocking throughput and the fastest
uploads. JAX had the shortest update latency. Fox and JAX both gained from
overlapping host work with GPU execution. Pipelining also removes the
profiling waits used to measure upload and update separately, so these
measurements do not isolate kernel speed.

With two steps in flight, JAX led Fox by 4.5% in the three runs per backend
above. In 13 later runs per backend, JAX led by 9.6%, with median throughput
of 244,008 tokens/s for JAX and 222,684 for Fox. The lead ranged from 9.2%
to 9.6% across the three repeat sets. Other jobs used the CPU during most
of those runs.

### How the Fox step changed

These measurements follow the original development order. The PR numbers
refer to the [earlier GPT trainer](https://github.com/mt-caret/fox/tree/3b38b0a0eb8151c91d9ddede49bb1e27e5ac7387/example/gpt)
and its predecessors, before the trainer moved after the runtime changes.

Counts cover physical transfers per step, including the loss download.
The second row uses separate scalar arguments. The last two rows run the same executable with
and without `-pipeline`. The CSV lists these seven configurations in the
same order, with three trials each.

| Configuration | Uploads | Downloads | Median tokens/s | Range |
| --- | ---: | ---: | ---: | ---: |
| Six uploads (#38) | 6 | 2 | 116,848 | 115,738–117,932 |
| Shared token windows, packing off | 5 | 2 | 114,860 | 114,202–115,609 |
| Pack host scalars (retired experiment) | 3 | 2 | 117,642 | 115,443–117,764 |
| Prove index bounds on upload (#40) | 3 | 1 | 123,823 | 113,898–125,485 |
| Generate dropout on device (#41) | 3 | 1 | 153,507 | 149,608–154,811 |
| Blocking with the new runtime (#42) | 3 | 1 | 154,307 | 153,158–159,557 |
| Pipeline two steps (#42) | 3 | 1 | 225,806 | 224,604–232,733 |

Packing reduced median upload time from 0.347 to 0.265 ms. The fastest
shared-window run with packing off was 129 tokens/s slower than the slowest
six-upload run. The throughput ranges for packing and index checks overlap
both of those ranges. Fox now keeps a single parameter layout for
host and device scalars, independent of their placement.

The larger gains came from replacing a host-generated dropout mask with
an eight-byte key and from pipelining. Together with the earlier changes,
these raised median throughput by 93% over #38. This includes the runtime change
in #42 and the different dropout stream in #41. It uses the sorting and
checkpointing code present at #42.

Training loss fell from 4.20 to about 1.99 in the final Fox configuration
and from 4.28 to about 1.94 in the Python runs. Each Fox run donated 78
state buffers per step. Different initial weights and random streams
preclude a direct comparison of final losses.

## Baseline on a shared RTX 4090

These measurements predate input packing. All implementations uploaded six tensors.

Each column reports the median across three runs in fresh processes,
rotating the order of the backends. Each run uses the median latency of
1,000 updates after 20 warmup steps. The [per-run data](rtx4090.csv)
include wall time and loss.

| Backend | Upload (ms) | Update (ms) | Combined (ms) | Update tokens/s | End-to-end tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fox, donated state | 0.36 | 2.88 | 3.24 | 177,588 | 115,910 |
| Fox, donated state, checks off | 0.36 | 2.72 | 3.09 | 188,315 | 119,262 |
| JAX 0.12.2, jit with donated state | 0.62 | 2.55 | 3.18 | 200,405 | 125,588 |
| PyTorch 2.16.0+cu132, compile | 0.13 | 3.17 | 3.29 | 161,698 | 127,533 |
| PyTorch 2.16.0+cu132, eager reference equations | 0.16 | 23.11 | 23.28 | 22,157 | 21,794 |

The eager row runs the same unfused equations as the compiled reference,
one operation at a time. PyTorch's built-in layer normalization, scaled
dot-product attention, gradient clipping and fused AdamW can run several
times faster. The row measures the cost of these particular equations
outside the compiler.

JAX had the lowest update latency. PyTorch uploaded each batch faster,
and compiled PyTorch had the highest median end-to-end throughput.
The JAX and compiled PyTorch throughput ranges overlap. This was a shared
machine, and wall times also depend on host work and scheduling.

Disabling Fox's index checks saved about 0.16 ms per update and one
blocking scalar download. End-to-end throughput varied from 105,307 to
121,809 tokens/s with checks off and 115,100 to 117,851 with checks on.
A separate dump of the checked XLA program had 84 inputs, including 78
donated state tensors. All 111 matrix products requested highest precision.

The Python runs used Python 3.12.3 and NumPy 2.5.5 with identical weights,
batches and masks. Training loss fell from 4.276 to about 2.06. Fox uses
its own random streams and went from 4.198 to about 1.98. These are timing
runs with different initializations, so the losses are only a sanity check.
