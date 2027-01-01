"""Measure time to a held-out character loss for four matched Fox decoders."""

import argparse
import csv
import itertools
import os
import statistics
import subprocess
import sys
from pathlib import Path

TRAINER = Path("_build/default/example/deepseek_moe/train.exe")
# Updates, batch, context, evaluation interval.
SIZES = {"tiny": (3000, 32, 32, 100), "medium": (1000, 24, 128, 50)}
WIDTHS = {
    "tiny": {"active": 400, "total": 3184, "wide": 512},
    "medium": {"active": 2832, "total": 23248, "wide": 3648},
}
PEAKS = {"tiny": "0.003", "medium": "0.0006"}
SEEDS = (42, 43, 44)
MODELS = ("moe", "active", "total", "wide")
FIELDS = (
    "size",
    "model",
    "seed",
    "step",
    "characters",
    "validation_ce",
    "training_s",
    "steady_s",
    "wall_s",
    "final_chars_per_s",
)


def log_path(directory, size, model, seed):
    return directory / f"{size}-{model}-{seed}.log"


def run(directory):
    directory.mkdir(parents=True)
    env = dict(
        os.environ,
        XLA_FLAGS="--xla_gpu_enable_triton_gemm=false",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    # Ensure the one-time download falls outside every measurement.
    subprocess.run(
        [TRAINER, "-shakespeare", "-steps", "1", "-eval-iters", "1"],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    for size, (steps, batch, _, interval) in SIZES.items():
        for i, seed in enumerate(SEEDS):
            for model in MODELS[i:] + MODELS[:i]:
                path = log_path(directory, size, model, seed)
                print(path, flush=True)
                variant = ["-ragged"] if model == "moe" else ["-dense", model]
                command = [
                    TRAINER,
                    "-cuda",
                    "-bf16",
                    "-fused-attention",
                    "-shakespeare",
                    "-check",
                    "-size",
                    size,
                    "-learning-rate",
                    PEAKS[size],
                    "-steps",
                    str(steps),
                    "-batch-size",
                    str(batch),
                    "-eval-interval",
                    str(interval),
                    "-eval-iters",
                    "16",
                    "-seed",
                    str(seed),
                    *variant,
                ]
                with path.open("xb") as log:
                    subprocess.run(
                        command,
                        check=True,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )


def collect(directory):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    for size, model, seed in itertools.product(SIZES, MODELS, SEEDS):
        steps, batch, context, interval = SIZES[size]
        path = log_path(directory, size, model, seed)
        points = []
        header = end = {}
        for line in path.read_text(errors="replace").splitlines():
            fields = dict(f.split("=", 1) for f in line.split() if "=" in f)
            if line.startswith(f"DeepSeekMoE {size} ") and "Shakespeare" in line:
                header = fields
            elif line.startswith("step="):
                points.append(fields)
            elif line.startswith("updates="):
                end = fields
        expected = {
            "seed": str(seed),
            "batch": str(batch),
            "context": str(context),
            "bf16": "true",
            "fused_attention": "true",
        }
        if model == "moe":
            expected["ragged"] = "true"
        else:
            expected["middle"] = str(WIDTHS[size][model])
        if "lr" in header:
            expected["lr"] = PEAKS[size]
        if (
            not expected.items() <= header.items()
            or end.get("updates") != str(steps - 1)
            or [int(p["step"]) for p in points] != list(range(0, steps + 1, interval))
        ):
            raise ValueError(f"Unexpected settings or incomplete run in {path}")
        for p in points:
            step = int(p["step"])
            characters = step * batch * context
            if int(p.get("tokens", "0")) != characters:
                raise ValueError(f"Unexpected character count in {path} at step {step}")
            writer.writerow(
                [
                    size,
                    model,
                    seed,
                    step,
                    characters,
                    p["validation_ce"],
                    p.get("training_s", "0"),
                    p.get("steady_s", "0"),
                    p["wall_s"],
                    end["tokens/s"] if step == steps else "",
                ]
            )


def report(path, target):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    print(f"First evaluation at or below {target:g} nats per character")
    print("size    model    runs  final_ce   chars/s   step  steady_s  wall_s")
    for size, model in itertools.product(SIZES, MODELS):
        final, reached = [], []
        for seed in SEEDS:
            run = [
                r
                for r in rows
                if (r["size"], r["model"], int(r["seed"])) == (size, model, seed)
            ]
            if not run or not run[-1]["final_chars_per_s"]:
                raise ValueError(f"Incomplete curve for {size} {model} seed {seed}")
            final.append(run[-1])
            first = next((r for r in run if float(r["validation_ce"]) <= target), None)
            if first is not None:
                reached.append(first)
        ce = statistics.median(float(r["validation_ce"]) for r in final)
        speed = statistics.median(int(r["final_chars_per_s"]) for r in final)
        times = ""
        if len(reached) == len(SEEDS):
            step, steady, wall = (
                statistics.median(float(r[key]) for r in reached)
                for key in ("step", "steady_s", "wall_s")
            )
            times = f"{step:6.0f} {steady:9.4f} {wall:7.4f}"
        print(
            f"{size:7} {model:7} {len(reached)}/{len(SEEDS)} "
            f"{ce:9.5f} {speed:9d} {times}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    launch = commands.add_parser("run", help="run the sweep in a fresh directory")
    launch.add_argument("directory", type=Path)
    launch.set_defaults(fn=run)
    read = commands.add_parser("collect", help="print the validation curves as CSV")
    read.add_argument("directory", type=Path)
    read.set_defaults(fn=collect)
    show = commands.add_parser("report", help="summarize a CSV across seeds")
    show.add_argument("path", type=Path)
    show.add_argument("--target", type=float, default=1.7)
    show.set_defaults(fn=report)
    args = vars(parser.parse_args())
    fn = args.pop("fn")
    fn(**args)


if __name__ == "__main__":
    main()
