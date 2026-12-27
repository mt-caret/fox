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
  -cuda -steps 100 -benchmark -precision highest
python benchmarks/gpt/reference.py jax --precision highest
python benchmarks/gpt/reference.py torch --precision highest
python benchmarks/gpt/reference.py torch-eager --precision highest
```

All four benchmarks request `highest` float32 matrix product precision by
default. The explicit request matters because XLA can generate TF32 kernels
even when TF32 is disabled in NVIDIA libraries. The other settings, `default`
and `high`, can select different algorithms across backends. In particular,
`default` leaves PyTorch's own setting in place.

## What the timers include

The model has 10,666,368 float32 parameters, six blocks, six heads, width
384 and tied embeddings. Each step trains on eight 64-token windows with
input dropout at 0.1, global gradient clipping at 1 and AdamW at a fixed
learning rate of 0.0003. Weights and optimizer state stay on the GPU.

- **Upload** starts with token IDs, labels, a dropout mask, the learning rate
  and two bias corrections on the host. It ends when all six inputs are ready
  on the GPU.
- **Update** starts with those inputs ready and ends when the forward pass,
  backward pass and optimizer update finish. It includes framework dispatch,
  synchronization and Fox's index checks. The combined timer covers upload
  and update together. Each timing has its own median.
- **End-to-end throughput** counts 40,960 tokens over the continuous wall time
  of steps 21–100. It includes sampling, mask generation, transfers, updates,
  reading each scalar loss and releasing inputs. It excludes initialization,
  warmup, validation and checkpointing.

The first update is reported separately. It can include compilation and
benefit from existing compiler caches.

## Results on a shared RTX 4090

Each entry is the median across three separate processes. Within each run
the latency columns use the median of 80 steps after 20 warmup steps.

| Backend | Upload (ms) | Update (ms) | Combined (ms) | Update tokens/s | End-to-end tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fox, release with donated state | 0.38 | 3.30 | 3.70 | 155,147 | 103,405 |
| JAX 0.12.2, jit with donated state | 0.65 | 2.65 | 3.30 | 193,061 | 116,230 |
| PyTorch 2.16.0+cu132, compile | 0.11 | 2.90 | 3.02 | 176,444 | 93,525 |
| PyTorch 2.16.0+cu132, eager | 0.14 | 23.41 | 23.55 | 21,873 | 21,251 |

JAX and compiled PyTorch both completed the update faster than Fox.
Including host work changed the order of Fox and compiled PyTorch. These
are measurements of the specific training loops above. Machine load,
compiler versions and the host code all affect the results.

The Python runs used Python 3.12.3 and NumPy 2.5.5 with identical weights,
batches and masks. Training loss fell from 4.2761 to 2.5915. Fox uses its
own random streams and went from 4.1983 to 2.5587. Fox donated 78 state
buffers per update and downloaded two scalars per step for bounds checking
and loss reporting.
