"""GPU training benchmark for the six-block Fox GPT, using PyTorch or JAX."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np


BATCH, TIME, WIDTH, HEADS, BLOCKS, VOCAB = 8, 64, 384, 6, 6, 65
BETA1, BETA2, EPS, DECAY = 0.9, 0.999, 1e-8, 0.1
RATE, DROPOUT = 3e-4, 0.1
GAMMA = 0x9E3779B97F4A7C15 - (1 << 64)


def initial_state(rng):
    shapes = [(VOCAB, WIDTH), (TIME, WIDTH)] + BLOCKS * [
        (WIDTH, 3 * WIDTH),
        (WIDTH, WIDTH),
        (WIDTH, 4 * WIDTH),
        (4 * WIDTH, WIDTH),
    ]
    params = tuple(rng.normal(0, 0.02, shape).astype(np.float32) for shape in shapes)
    zeros = lambda: tuple(np.zeros_like(x) for x in params)
    return params, zeros(), zeros()


def load_tokens(path):
    # Use the same cached text and sorted character IDs as the Fox example.
    text = path.read_bytes()
    text = text[: len(text) * 9 // 10]
    alphabet = sorted(set(text))
    if len(alphabet) != VOCAB:
        raise ValueError("Expected Tiny Shakespeare with 65 distinct bytes")
    lookup = np.zeros(256, np.int64)
    lookup[alphabet] = np.arange(VOCAB)
    return lookup[np.frombuffer(text, dtype=np.uint8)]


def batch(rng, tokens, step, *, device_inputs):
    starts = rng.integers(len(tokens) - TIME, size=(BATCH, 1))
    rows = tokens[starts + np.arange(TIME + 1)]
    scalars = (
        np.float32(RATE),
        np.float32(1 / (1 - BETA1**step)),
        np.float32(1 / (1 - BETA2**step)),
    )
    if device_inputs:
        key = rng.integers(-(1 << 63), 1 << 63, dtype=np.int64)
        return rows, key, np.asarray(scalars)
    mask = rng.random((BATCH, TIME, WIDTH), dtype=np.float32) >= DROPOUT
    return (
        np.ascontiguousarray(rows[:, :-1]),
        np.ascontiguousarray(rows[:, 1:]),
        mask,
        *scalars,
    )


def device_mask(key, index, gamma=GAMMA):
    """Fox's counter-based SplitMix64, using signed Int64 on both backends."""
    def mix(x, shift):
        # Mask off the sign extension from arithmetic right shift.
        return x ^ ((x >> shift) & ((1 << (64 - shift)) - 1))

    z = key + (index + 1) * gamma
    z = mix(z, 30) * (0xBF58476D1CE4E5B9 - (1 << 64))
    z = mix(z, 27) * (0x94D049BB133111EB - (1 << 64))
    bits = mix(z, 31)
    return (bits >= int((DROPOUT - 0.5) * (1 << 64))).reshape(BATCH, TIME, WIDTH)


def clip_by_global_norm(xp, gradients):
    """Match Fox_optim's unit-norm clipping in the gradients' precision."""
    scale = xp.stack([xp.abs(g).max() for g in gradients]).max()
    one = xp.ones_like(scale)
    scale = xp.where(scale == 0, one, scale)
    normalized = tuple(g / scale for g in gradients)
    norm = xp.sqrt(sum((g * g).sum() for g in normalized))
    # Scaling the original gradients by 1 / (scale * norm) can underflow.
    limit = one / xp.where(norm == 0, one, norm)
    # Preserve exact-threshold gradients and propagate a NaN limit to every leaf.
    within_limit = scale <= limit
    return tuple(xp.where(within_limit, g, n * limit) for n, g in zip(normalized, gradients))


def training_step(
    xp, value_and_grad, permute, gelu, softmax, loss_fn, causal, make_mask, linear
):
    """Share the model and AdamW equations while using each backend's AD and kernels."""
    depth = WIDTH // HEADS

    def project(x):
        return permute(x.reshape(BATCH, TIME, HEADS, depth), (0, 2, 1, 3))

    def normalize(x):
        centered = x - x.mean(axis=-1, keepdims=True)
        return centered / xp.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)

    def loss(params, tokens, labels, mask):
        embeddings, positions = params[:2]
        x = (embeddings[tokens] + positions) * mask / (1 - DROPOUT)
        for i in range(2, len(params), 4):
            qkv, out, up, down = params[i : i + 4]
            h = linear(normalize(x), qkv)
            q, k, v = (project(h[..., j * WIDTH : (j + 1) * WIDTH]) for j in range(3))
            scores = (q @ k.swapaxes(-2, -1)) / math.sqrt(depth)
            weights = softmax(xp.where(causal, scores, -math.inf), -1)
            context = permute(weights @ v, (0, 2, 1, 3)).reshape(BATCH, TIME, WIDTH)
            x = x + linear(context, out)
            x = x + linear(gelu(linear(normalize(x), up)), down)
        logits = normalize(x) @ embeddings.T
        return loss_fn(logits, labels)

    differentiate = value_and_grad(loss)

    def step(state, inputs):
        params, moment, variance = state
        if len(inputs) == 3:
            windows, key, scalars = inputs
            tokens, labels = windows[:, :-1], windows[:, 1:]
            rate, correct_m, correct_v = scalars[0], scalars[1], scalars[2]
            mask = make_mask(key)
        else:
            tokens, labels, mask, rate, correct_m, correct_v = inputs
        loss_value, gradients = differentiate(params, tokens, labels, mask)
        gradients = clip_by_global_norm(xp, gradients)
        m = tuple(BETA1 * a + (1 - BETA1) * g for a, g in zip(moment, gradients))
        v = tuple(BETA2 * b + (1 - BETA2) * (g * g) for b, g in zip(variance, gradients))
        weights = tuple(
            w - rate * ((a * correct_m) / (xp.sqrt(b * correct_v) + EPS) + DECAY * w)
            for w, a, b in zip(params, m, v)
        )
        return (weights, m, v), loss_value

    return step


def prepare(args, upload):
    rng = np.random.default_rng(args.seed)
    tokens = load_tokens(args.data)
    host = initial_state(rng)
    parameters = sum(w.size for w in host[0])
    state = tuple(upload(group) for group in host)
    return rng, tokens, parameters, state


def run_blocking(args, step, upload, synchronize):
    rng, tokens, parameters, state = prepare(args, upload)
    synchronize(state)
    uploads, updates, combined = [], [], []
    losses = []
    # Synchronize input transfers before timing the training computation.
    # Keep a separate continuous wall clock for steady-state loop throughput.
    for i in range(1, args.steps + 1):
        if i == args.warmup + 1:
            wall_start = time.perf_counter()
        inputs = batch(rng, tokens, i, device_inputs=args.device_inputs)
        start = time.perf_counter()
        device_inputs = upload(inputs)
        synchronize(device_inputs)
        ready = time.perf_counter()
        state, loss = step(state, device_inputs)
        synchronize((state, loss))
        done = time.perf_counter()
        uploads.append(1000 * (ready - start))
        updates.append(1000 * (done - ready))
        combined.append(1000 * (done - start))
        losses.append(float(loss))
        del device_inputs, inputs, loss
    wall_seconds = time.perf_counter() - wall_start
    warmed = statistics.median(updates[args.warmup :])
    timings = dict(
        first_update_ms=updates[0],
        median_upload_ms=statistics.median(uploads[args.warmup :]),
        median_update_ms=warmed,
        median_upload_and_update_ms=statistics.median(combined[args.warmup :]),
        update_tokens_per_second=1000 * BATCH * TIME / warmed,
    )
    return parameters, losses, wall_seconds, timings


def run_pipeline(args, step, upload, synchronize, stage_loss):
    rng, tokens, parameters, state = prepare(args, upload)
    losses = []

    def run(steps):
        nonlocal state
        pending = None
        for i in steps:
            inputs = batch(rng, tokens, i, device_inputs=args.device_inputs)
            state, loss = step(state, upload(inputs))
            read_loss = stage_loss(loss)
            if pending is not None:
                losses.append(pending())
            pending = read_loss
        # The last loss may be ready before the optimizer finishes.
        synchronize(state)
        if pending is not None:
            losses.append(pending())

    run(range(1, args.warmup + 1))
    start = time.perf_counter()
    run(range(args.warmup + 1, args.steps + 1))
    return parameters, losses, time.perf_counter() - start


def benchmark(args, version, device, step, upload, synchronize, peak_bytes, stage_loss):
    if args.pipeline:
        parameters, losses, wall_seconds = run_pipeline(
            args, step, upload, synchronize, stage_loss
        )
        timings = dict(pipeline=True)
        memory = {}
    else:
        parameters, losses, wall_seconds, timings = run_blocking(
            args, step, upload, synchronize
        )
        memory = dict(peak_mib=peak_bytes() / 2**20)
    if not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError("Non-finite loss")
    samples = args.steps - args.warmup
    print(
        json.dumps(
            dict(
                backend=args.backend,
                version=version,
                device=device,
                precision=args.precision,
                bf16=args.bf16,
                parameters=parameters,
                device_inputs=args.device_inputs,
                steps=args.steps,
                warmup=args.warmup,
                **timings,
                end_to_end_seconds=wall_seconds,
                end_to_end_tokens_per_second=samples * BATCH * TIME / wall_seconds,
                **memory,
                first_loss=losses[0],
                final_loss=losses[-1],
            ),
            indent=2,
        )
    )


def run_jax(args):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)  # retain int64 token IDs
    jax.config.update("jax_default_matmul_precision", args.precision)
    device = jax.devices("gpu")[0]
    causal = jnp.tri(TIME, dtype=bool)

    def linear(x, weight):
        if args.bf16:
            projection = x.astype(jnp.bfloat16) @ weight.astype(jnp.bfloat16)
            return projection.astype(jnp.float32)
        return x @ weight

    def loss(logits, labels):
        logp = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.take_along_axis(logp, labels[..., None], axis=-1).mean()

    def stage_loss(loss):
        loss.copy_to_host_async()
        return lambda: float(loss)

    step = training_step(
        jnp,
        jax.value_and_grad,
        jnp.transpose,
        jax.nn.gelu,
        jax.nn.softmax,
        loss,
        causal,
        lambda key: device_mask(key, jnp.arange(BATCH * TIME * WIDTH, dtype=jnp.int64)),
        linear,
    )
    benchmark(
        args,
        jax.__version__,
        device.device_kind,
        jax.jit(step, donate_argnums=(0,)),
        lambda xs: jax.device_put(xs, device),
        jax.block_until_ready,
        lambda: device.memory_stats()["peak_bytes_in_use"],
        stage_loss,
    )


def run_torch(args):
    import torch
    import torch.nn.functional as F

    if args.precision != "default":
        torch.set_float32_matmul_precision(args.precision)
    args.precision = torch.get_float32_matmul_precision()
    causal = torch.ones((TIME, TIME), dtype=torch.bool, device="cuda").tril()
    # Keep the multiplier out of Triton's symbolic index expressions. Folding
    # WIDTH * GAMMA produces an integer literal too large for Int64.
    gamma = torch.tensor(GAMMA, dtype=torch.int64, device="cuda")

    def make_mask(key):
        index = torch.arange(BATCH * TIME * WIDTH, dtype=torch.int64, device="cuda")
        return device_mask(key, index, gamma)

    if args.bf16:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def linear(x, weight):
        if args.bf16:
            return (x.bfloat16() @ weight.bfloat16()).float()
        return x @ weight

    def loss(logits, labels):
        return F.cross_entropy(logits.reshape(-1, VOCAB), labels.reshape(-1))

    # The pipeline reads step i before submitting i+2. Its two slots can
    # therefore be reused without allocating pinned memory or events per step.
    if args.pipeline:
        slots = itertools.cycle(
            [
                (
                    torch.empty((), dtype=torch.float32, device="cpu", pin_memory=True),
                    torch.cuda.Event(),
                )
                for _ in range(2)
            ]
        )

    def stage_loss(loss):
        # Queue the copy before the next update. Calling float on a CUDA tensor
        # after the next launch would wait for that update on the same stream.
        host, ready = next(slots)
        host.copy_(loss.detach(), non_blocking=True)
        ready.record()

        def read():
            ready.synchronize()
            return float(host)

        return read

    def value_and_grad(f):
        derivative = torch.func.grad_and_value(f)

        def call(*inputs):
            gradients, value = derivative(*inputs)
            return value, gradients

        return call

    step = training_step(
        torch,
        value_and_grad,
        torch.permute,
        lambda x: F.gelu(x, approximate="tanh"),
        F.softmax,
        loss,
        causal,
        make_mask,
        linear,
    )
    if args.backend == "torch":
        step = torch.compile(step, fullgraph=True)
    benchmark(
        args,
        torch.__version__,
        torch.cuda.get_device_name(),
        step,
        lambda xs: tuple(torch.as_tensor(x).to("cuda", non_blocking=True) for x in xs),
        lambda _: torch.cuda.synchronize(),
        torch.cuda.max_memory_allocated,
        stage_loss,
    )


if __name__ == "__main__":
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["jax", "torch", "torch-eager"])
    parser.add_argument("--steps", type=int, default=1020)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--device-inputs",
        action="store_true",
        help="Upload windows, a dropout key and scalars, then generate the mask on device",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Submit each update before reading the previous loss and time the full loop",
    )
    parser.add_argument(
        "--precision", choices=("default", "high", "highest"), default="highest"
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use Bfloat16 for the four linear projections in each block",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=cache / "fox" / "tinyshakespeare.txt")
    args = parser.parse_args()
    if not 0 <= args.warmup < args.steps:
        parser.error("Require 0 <= warmup < steps")
    (run_jax if args.backend == "jax" else run_torch)(args)
