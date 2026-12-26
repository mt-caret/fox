# GPU reference runs

[reference.py](reference.py) benchmarks one GPT training update in JAX or
PyTorch using the same six-block architecture as the Fox benchmark. Python
is optional and stays outside the Fox build and tests.

From the repository root, run each backend in a separate process. Fox
fetches Tiny Shakespeare on first use. The optional comparison scripts
read the same cache and accept `--data PATH` to use an existing copy.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
opam exec -- dune exec --profile release example/gpt/train.exe -- -cuda -steps 100 -benchmark
python benchmarks/gpt/reference.py jax
python benchmarks/gpt/reference.py torch
python benchmarks/gpt/reference.py torch-eager
```

The benchmark trains 10,666,368 float32 parameters with batches of eight
64-token windows, a width of 384, six attention heads and tied embeddings.
Each update includes host-to-device transfers, a forward and backward pass,
global gradient clipping at 1 and AdamW at a constant learning rate of
0.0003. The input embedding dropout rate is 0.1. NumPy generates identical
weights, batches and masks for the Python runs. Fox uses its own RNG.

Each timed update blocks on the GPU. Sampling and scalar loss reads happen
outside the timer. The first update includes compilation where applicable.
The median covers steps 21–100. Allocator peaks use each framework's own
accounting and may cover different buffers.

One local run on a shared RTX 4090 with NumPy 2.5.5 and Python 3.12.3 gave
the following results. The three Python runs reduced loss from 4.2761
to 2.5915. Fox went from 4.1983 to 2.5587 with its own initialization.
Timing varies with machine load and compiler settings. This comparison
measures the update only, excluding host-side batch and mask production.

| Backend | First update | Median update | Tokens/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Fox, release with donated state | 7.68 s | 3.12 ms | 163,981 | — |
| JAX 0.12.2, jit with donated state | 10.17 s | 3.72 ms | 137,662 | 435 |
| PyTorch 2.16.0+cu132, compile | 21.90 s | 3.54 ms | 144,478 | 339 |
| PyTorch 2.16.0+cu132, eager | 3.98 s | 21.17 ms | 24,183 | 378 |


Fox sampled 128.3 MiB of live PJRT allocations after updates. This
excludes temporary buffers used during execution, so the table leaves
the Fox allocator peak blank. Fox reported 7,800 donations over 100 steps.
