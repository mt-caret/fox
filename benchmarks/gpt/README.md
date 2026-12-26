# GPU reference runs

[reference.py](reference.py) benchmarks one GPT training update in JAX or
PyTorch using the same six-block architecture as the Fox benchmark. Python
is optional and stays outside the Fox build and tests.

After a Fox nanoGPT training run has cached Tiny Shakespeare, run each
backend in a separate process. Pass `--data PATH` to use an existing copy.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
python reference.py jax
python reference.py torch
python reference.py torch-eager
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
the following results. All three runs reduced loss from 4.2761 to 2.5915.

| Backend | First update | Median update | Tokens/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| JAX 0.12.2, jit with donated state | 10.17 s | 3.72 ms | 137,662 | 435 |
| PyTorch 2.16.0+cu132, compile | 21.90 s | 3.54 ms | 144,478 | 339 |
| PyTorch 2.16.0+cu132, eager | 3.98 s | 21.17 ms | 24,183 | 378 |
