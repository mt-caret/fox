"""Measure the pinned nanoGPT Shakespeare run on one CUDA device."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

REVISION = "3adf61e154c3fe3fca428ad6bc3818b27a3b8291"
CONFIG = "config/train_shakespeare_char.py"
PREPARE = "data/shakespeare_char/prepare.py"
SOURCES = ["train.py", "model.py", "configurator.py", CONFIG, PREPARE]
SOURCE_HASH = "0278db841b23bcd0459f7f38a8f731daedab159de407b4067bbc991bb5f2c16b"
DATA_HASH = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
TARGET = 1.4697


def prepare(args):
    digest = hashlib.sha256()
    for name in SOURCES:
        content = (args.checkout / name).read_bytes()
        digest.update(hashlib.sha256(content).digest())
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_bytes(content)
    if digest.hexdigest() != SOURCE_HASH:
        raise ValueError(f"Expected unmodified nanoGPT sources at {REVISION}")
    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_HASH:
        raise ValueError("Expected the Fox Tiny Shakespeare corpus")
    Path(PREPARE).with_name("input.txt").write_bytes(data)
    subprocess.run([sys.executable, PREPARE], check=True)


def train(args, start):
    # Monitor only the module body. The model, loader, optimizer, and compiled
    # graphs run unchanged. The source digest above pins these line numbers.
    script = compile(Path("train.py").read_bytes(), "train.py", "exec")
    env = {"__name__": "__main__", "__file__": "train.py"}
    sys.path.insert(0, os.getcwd())
    sys.argv = [
        "train.py",
        CONFIG,
        f"--out_dir={str(args.output)!r}",
        "--compile=True",
        "--dtype=bfloat16",
        f"--batch_size={args.batch_size}",
        f"--max_iters={args.steps}",
        f"--eval_interval={args.eval_interval}",
        f"--eval_iters={args.eval_iters}",
    ]
    rows = []
    summary = {}
    train_seconds = 0.0
    train_start = evaluation_start = None

    def record(_code, line):
        nonlocal train_seconds, train_start, evaluation_start
        if line not in (264, 265, 287, 317):
            return sys.monitoring.DISABLE
        step = env["iter_num"]
        torch = env["torch"]
        if line == 264:  # Before estimate_loss()
            torch.cuda.synchronize()
            evaluation_start = perf_counter()
            if train_start is None:
                summary["setup_seconds"] = evaluation_start - start
            else:
                train_seconds += evaluation_start - train_start
        elif line == 265:  # Both train and validation estimates are available
            now = perf_counter()
            losses = env["losses"]
            row = {
                "step": step,
                "tokens": step * env["tokens_per_iter"],
                "train_loss": float(losses["train"]),
                "val_loss": float(losses["val"]),
                "wall_seconds": now - start,
                "train_seconds": train_seconds,
                "eval_seconds": now - evaluation_start,
                "peak_bytes": torch.cuda.max_memory_allocated(),
            }
            if not (
                math.isfinite(row["train_loss"]) and math.isfinite(row["val_loss"])
            ):
                raise ValueError(f"Nonfinite loss at step {step}")
            with (args.output / "curve.csv").open("a") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if not rows:
                    writer.writeheader()
                writer.writerow(row)
            rows.append(row)
        elif line == 287 and step % args.eval_interval == 0:  # After checkpoint
            train_start = perf_counter()
        elif line == 317:  # First optimizer update, including lazy compilation
            if step == 0:
                torch.cuda.synchronize()
                summary["first_update_seconds"] = perf_counter() - train_start
            return sys.monitoring.DISABLE

    monitor = sys.monitoring
    tool = 3
    monitor.use_tool_id(tool, "nanoGPT evaluation timing")
    monitor.register_callback(tool, monitor.events.LINE, record)
    monitor.set_local_events(tool, script, monitor.events.LINE)
    try:
        exec(script, env)  # noqa: S102  The source hash pins the script.
    finally:
        monitor.set_local_events(tool, script, 0)
        monitor.register_callback(tool, monitor.events.LINE, None)
        monitor.free_tool_id(tool)

    torch = env["torch"]
    if [r["step"] for r in rows] != list(range(0, args.steps + 1, args.eval_interval)):
        raise RuntimeError("Missing evaluations")
    summary.update(
        revision=REVISION,
        first_eval_seconds=rows[0]["eval_seconds"],
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        numpy=env["np"].__version__,
        gpu=torch.cuda.get_device_name(),
        config=env["config"],
        target=TARGET,
        best=min(rows, key=lambda row: row["val_loss"]),
        first_at_target=next((row for row in rows if row["val_loss"] <= TARGET), None),
        last=rows[-1],
    )
    # Both training and evaluation have compiled by the second evaluation.
    if len(rows) > 2:
        summary["steady_train_tokens_per_second"] = (
            rows[-1]["tokens"] - rows[1]["tokens"]
        ) / (rows[-1]["train_seconds"] - rows[1]["train_seconds"])
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(report + "\n")
    print(report)


def main():
    start = perf_counter()
    if sys.version_info < (3, 12):
        raise RuntimeError("The evaluation timer needs Python 3.12 or newer")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument(
        "--data", type=Path, default=cache / "fox" / "tinyshakespeare.txt"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=200)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.eval_iters) < 1:
        parser.error("All counts must be positive")
    if args.steps % args.eval_interval:
        parser.error("--steps must be a multiple of --eval-interval")
    if int(os.environ.get("RANK", "-1")) != -1:
        parser.error("Run on a single CUDA device")
    args.output = args.output.resolve()
    args.checkout = args.checkout.resolve()
    args.data = args.data.resolve()
    args.output.mkdir(parents=True)
    with TemporaryDirectory() as working, chdir(working):
        prepare(args)
        train(args, start)


if __name__ == "__main__":
    main()
