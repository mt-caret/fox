"""Measure the pinned nanoGPT Shakespeare or OpenWebText run on one CUDA device."""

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
SHAKESPEARE = "config/train_shakespeare_char.py"
GPT2 = "config/train_gpt2.py"
PREPARE = "data/shakespeare_char/prepare.py"
SOURCE_HASH = {
    SHAKESPEARE: "0278db841b23bcd0459f7f38a8f731daedab159de407b4067bbc991bb5f2c16b",
    GPT2: "b0819a289aaec77cb8068cab35b45f40d91a605f3a37d5746551f87f4c2fc77f",
}
DATA_HASH = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
TARGET = 1.4697
FALLBACKS = {
    "sdpa": (
        "self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')",
        "self.flash = False",
    ),
    "fused-adamw": (
        "use_fused = fused_available and device_type == 'cuda'",
        "use_fused = False",
    ),
}


def prepare(args):
    digest = hashlib.sha256()
    sources = ["train.py", "model.py", "configurator.py", args.config]
    if args.config == SHAKESPEARE:
        sources.append(PREPARE)
    for name in sources:
        content = (args.checkout / name).read_bytes()
        digest.update(hashlib.sha256(content).digest())
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_bytes(content)
    if digest.hexdigest() != SOURCE_HASH[args.config]:
        raise ValueError(f"Expected unmodified nanoGPT sources at {REVISION}")
    if args.config == GPT2:
        # Share the exact token streams with Fox. Only expose these two files
        # to the loader. A meta.pkl would override nanoGPT's padded vocabulary.
        if sys.byteorder != "little":
            raise RuntimeError("nanoGPT expects native uint16 token files")
        directory = Path("data/openwebtext")
        directory.mkdir(parents=True)
        for name in ("train.bin", "val.bin"):
            path = args.openwebtext / name
            size = path.stat().st_size
            if size % 2 or size <= 2 * 1024:
                raise ValueError(f"Expected more than 1024 uint16 tokens in {path}")
            (directory / name).symlink_to(path)
        return
    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_HASH:
        raise ValueError("Expected the Fox Tiny Shakespeare corpus")
    Path(PREPARE).with_name("input.txt").write_bytes(data)
    subprocess.run([sys.executable, PREPARE], check=True)


def ablate(operations):
    # Force nanoGPT's own fallback paths in the temporary, hash-checked
    # copy. This leaves train.py, including all timing points, untouched.
    path = Path("model.py")
    model = path.read_text()
    for operation in operations:
        before, after = FALLBACKS[operation]
        if model.count(before) != 1:
            raise ValueError(f"Expected exactly one {operation} switch")
        model = model.replace(before, after)
    path.write_text(model)


def train(args, start):
    # Monitor only the module body. The source digest pins these line numbers.
    script = compile(Path("train.py").read_bytes(), "train.py", "exec")
    env = {"__name__": "__main__", "__file__": "train.py"}
    sys.path.insert(0, os.getcwd())
    sys.argv = [
        "train.py",
        args.config,
        f"--out_dir={str(args.output)!r}",
        "--wandb_log=False",
        "--compile=True",
        "--dtype=bfloat16",
        f"--batch_size={args.batch_size}",
        f"--gradient_accumulation_steps={args.gradient_accumulation_steps}",
        f"--log_interval={args.log_interval}",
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
        tokens_per_update=env["tokens_per_iter"],
        best=min(rows, key=lambda row: row["val_loss"]),
        last=rows[-1],
    )
    if args.ablate:
        summary["ablations"] = args.ablate
    if args.config == SHAKESPEARE:
        summary.update(
            target=TARGET,
            first_at_target=next(
                (row for row in rows if row["val_loss"] <= TARGET), None
            ),
        )
    else:
        summary["corpus_tokens"] = {
            split: (args.openwebtext / f"{split}.bin").stat().st_size // 2
            for split in ("train", "val")
        }
    # Both training and evaluation have compiled by the second evaluation.
    if len(rows) > 2:
        summary["steady_train_tokens_per_second"] = (
            rows[-1]["tokens"] - rows[1]["tokens"]
        ) / (rows[-1]["train_seconds"] - rows[1]["train_seconds"])
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(report + "\n")
    print(report)


def positive_count(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive count")
    return count


def main():
    start = perf_counter()
    if sys.version_info < (3, 12):
        raise RuntimeError("The evaluation timer needs Python 3.12 or newer")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--data", type=Path, help="Tiny Shakespeare text file")
    corpus.add_argument(
        "--openwebtext", type=Path, help="GPT-2 train.bin and val.bin directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ablate",
        choices=FALLBACKS,
        action="append",
        help="Force a nanoGPT fallback path in the temporary model copy",
    )
    parser.add_argument("--steps", type=positive_count)
    parser.add_argument("--batch-size", type=positive_count)
    parser.add_argument("--gradient-accumulation-steps", type=positive_count)
    parser.add_argument("--eval-interval", type=positive_count)
    parser.add_argument("--eval-iters", type=positive_count, default=200)
    parser.add_argument("--log-interval", type=positive_count, default=10)
    args = parser.parse_args()
    gpt2 = args.openwebtext is not None
    args.config = GPT2 if gpt2 else SHAKESPEARE
    args.steps = args.steps or (600_000 if gpt2 else 5_000)
    args.batch_size = args.batch_size or (12 if gpt2 else 64)
    args.gradient_accumulation_steps = args.gradient_accumulation_steps or (
        40 if gpt2 else 1
    )
    args.eval_interval = args.eval_interval or (1_000 if gpt2 else 250)
    if args.ablate:
        args.ablate = sorted(set(args.ablate))
    if args.steps % args.eval_interval:
        parser.error("--steps must be a multiple of --eval-interval")
    if int(os.environ.get("RANK", "-1")) != -1:
        parser.error("Run on a single CUDA device")
    args.output = args.output.resolve()
    args.checkout = args.checkout.resolve()
    if gpt2:
        args.openwebtext = args.openwebtext.resolve()
    else:
        args.data = (args.data or cache / "fox" / "tinyshakespeare.txt").resolve()
    args.output.mkdir(parents=True)
    with TemporaryDirectory() as working, chdir(working):
        prepare(args)
        if args.ablate:
            ablate(args.ablate)
        train(args, start)


if __name__ == "__main__":
    main()
