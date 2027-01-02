"""Alternate unmodified llm.c and Fox training runs on one GPU."""

import argparse
import csv
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import time
from pathlib import Path


VARIANTS = ("fox", "llmc", "llmc-ge1", "llmc-ge2")
BATCHES = (12, 24, 40, 64)
METRICS = [
    "training_seconds", "wall_seconds", "tokens_per_second", "wall_tokens_per_second",
    "val_0", "val_20", "val_40", "val_60",
]


def batches():
    # Each trainer runs first, second, third and fourth once per batch size.
    for trial in range(4):
        for i in range(4):
            j = (trial + i) % 4
            batch = BATCHES[j]
            tokens = 524288 if batch == 64 else 491520
            for pos in range(4):
                variant = VARIANTS[(trial + j + pos) % 4]
                yield trial + 1, pos + 1, batch, tokens, variant


def prepare(corpus, destination):
    """Put llm.c's version-1 header before the original uint16 token bytes."""
    destination.mkdir()
    for split in ("train.bin", "val.bin"):
        path = corpus / split
        size = path.stat().st_size
        if not size or size % 2:
            raise ValueError(f"Expected a nonempty uint16 file at {path}")
        if size // 2 >= 2**31:
            raise ValueError(f"Use a smaller shard at {path} for llm.c's int32 token count")
        with path.open("rb") as src:
            header = struct.pack("<iii", 20240520, 1, (size - 1024) // 2)
            if size >= 1024 and src.read(len(header)) == header:
                raise ValueError(
                    f"Found an llm.c header at {path}. Use the original nanoGPT tokens"
                )
            src.seek(0)
            with (destination / split).open("xb") as dst:
                dst.write(struct.pack("<iii", 20240520, 1, size // 2).ljust(1024, b"\0"))
                shutil.copyfileobj(src, dst)


def command(args, variant, batch, tokens):
    if variant == "fox":
        return [
            args.fox, "-cuda", "-fused-attention", "-fused-layer-norm", "-online-loss",
            "-openwebtext", args.corpus, "-steps", 60, "-eval-interval", 20,
            "-eval-iters", 3, "-log-interval", 2, "-batch-size", batch,
            "-gradient-accumulation-steps", tokens // (batch * 1024),
        ]
    data = args.output / "data"
    cmd = [
        args.llmc, "-i", data / "train.bin", "-j", data / "val.bin",
        "-v", 20, "-m", 3, "-s", 0, "-h", 0, "-b", batch, "-t", 1024,
        "-d", tokens, "-x", 60, "-r", 0, "-z", 0, "-c", 0.1, "-l", 0.0006,
        "-q", 0.1, "-u", 2001, "-w", 1, "-e", "d12",
    ]
    if variant != "llmc":
        cmd += ["-ge", variant[-1]]
    return cmd


def measure(variant, lines):
    """Read timed stdout lines, excluding updates 1–20 and all validation passes."""
    losses = []
    training = {}
    validation_end = {}
    update_end = {}
    for elapsed, line in lines:
        if "skipping update" in line:
            raise ValueError(line)
        if variant == "fox":
            if line.startswith("validation step="):
                metrics = dict(pair.split("=") for pair in line.split()[1:])
                step = int(metrics["step"])
                validation_end[step] = elapsed
                losses.append(float(metrics["val"]))
                training[step] = float(metrics["training_s"])
            elif line.startswith("update step="):
                metrics = dict(pair.split("=") for pair in line.split()[1:])
                if not math.isfinite(float(metrics["loss"])):
                    raise ValueError(line)
                step = int(metrics["step"])
                update_end[step] = elapsed
        elif line.startswith("val loss "):
            validation_end[20 * len(losses)] = elapsed
            losses.append(float(line.split()[-1]))
        elif match := re.match(r"step\s+(\d+)/60 \| loss (\S+).*? (\S+) ms \|", line):
            if not math.isfinite(float(match[2])):
                raise ValueError(line)
            step = int(match[1])
            update_end[step] = elapsed
            # The tok/s counter is an exponential moving average. Use the raw CUDA times.
            training[step] = float(match[3]) / 1000
    if len(losses) != 4 or list(validation_end) != [0, 20, 40, 60] or not all(map(math.isfinite, losses)):
        raise ValueError("Missing or nonfinite validation loss")
    if variant == "fox":
        seconds = training[60] - training[20]
    else:
        if list(training) != list(range(1, 61)):
            raise ValueError("Missing training updates")
        seconds = sum(training[k] for k in range(21, 61))
    wall = sum(update_end[k + 20] - validation_end[k] for k in (20, 40))
    if not (0 < seconds < math.inf and 0 < wall < math.inf):
        raise ValueError("Missing or invalid timing")
    return seconds, wall, losses


def run(cmd, directory, *, cuda_cache=None):
    directory.mkdir()
    cmd = ["stdbuf", "-oL", "-eL", *map(str, cmd)]
    (directory / "command.txt").write_text(shlex.join(cmd) + "\n")
    env = os.environ.copy()
    for flag in ("NVIDIA_TF32_OVERRIDE", "XLA_FLAGS", "XLA_PJRT_GPU_VALIDATE_TOPOLOGY"):
        env.pop(flag, None)
    env.update(
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2",
        CUDA_CACHE_PATH=str(cuda_cache or directory / "cuda"),
        TRITON_CACHE_DIR=str(directory / "triton"),
    )
    with (directory / "run.log").open("wb") as out:
        start = time.monotonic()
        with subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0
        ) as child:
            for data in child.stdout:
                elapsed = time.monotonic() - start
                out.write(data)
                yield elapsed, data.decode(errors="replace").strip()
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, cmd)


def metrics(variant, tokens, cmd, directory, *, cuda_cache=None):
    seconds, wall, losses = measure(variant, run(cmd, directory, cuda_cache=cuda_cache))
    speed = round(40 * tokens / seconds)
    print(directory.name, speed, "tokens/s", flush=True)
    return [f"{seconds:.6f}", f"{wall:.6f}", speed, round(40 * tokens / wall), *losses]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("fox", "llmc", "output", "corpus"):
        parser.add_argument("--" + option, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--batch-size", type=int, choices=BATCHES)
    parser.add_argument("--trials", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    prepare(args.corpus, args.output / "data")
    with (args.output / "llmc.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([
            "trial", "position", "model", "batch_size", "microbatches", "tokens_per_update",
            *METRICS,
        ])
        for trial, pos, batch, tokens, variant in batches():
            if trial > args.trials or (args.batch_size and batch != args.batch_size):
                continue
            directory = args.output / f"r{trial}-b{batch}-{variant}"
            cmd = command(args, variant, batch, tokens)
            result = metrics(variant, tokens, cmd, directory)
            writer.writerow([
                trial, pos, variant, batch, tokens // (batch * 1024), tokens,
                *result,
            ])
            out.flush()


if __name__ == "__main__":
    main()
