"""Compare full GPT-2 training updates from Fox, nanoGPT and llm.c on one GPU."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import llmc
import reference


FOX_OPTIONS = {
    "fox": (),
    "fox-tanh": ("-tanh-gelu",),
    "fox-bf16": ("-bf16-residual",),
    "fox-both": ("-bf16-residual", "-tanh-gelu"),
}
MODELS = (*FOX_OPTIONS, "llmc-ge2", "nanogpt")
BATCHES = (12, 64)


def schedule():
    # A balanced Latin square. For each batch size every model occupies every
    # position once, and every ordered pair of neighbors occurs exactly once.
    offsets = (0, 1, 5, 2, 4, 3)
    for trial in range(len(MODELS)):
        for batch in BATCHES if trial % 2 == 0 else reversed(BATCHES):
            tokens = 524288 if batch == 64 else 491520
            rotation = trial + (3 if batch == 64 else 0)
            for position, offset in enumerate(offsets, 1):
                model = MODELS[(rotation + offset) % len(MODELS)]
                yield trial + 1, position, batch, tokens, model


def nanogpt(args, directory, batch, tokens):
    script = Path(__file__).with_name("reference.py")
    # Use the Python environment's CUDA libraries for torch.compile. The
    # caller can select separate CUDA libraries for the two native programs.
    cmd = [
        "env", "-u", "LD_LIBRARY_PATH", "TORCHINDUCTOR_COMPILE_THREADS=4",
        sys.executable, "-u", script, args.nanogpt, "--output", directory / "training",
        "--openwebtext", args.corpus, "--steps", 60, "--eval-interval", 20,
        "--eval-iters", 3, "--log-interval", 2, "--batch-size", batch,
        "--gradient-accumulation-steps", tokens // (1024 * batch),
    ]
    for _ in llmc.run(cmd, directory):
        pass
    training = directory / "training"
    meta = json.loads((training / "summary.json").read_text())
    config = meta["config"]
    expected = {
        "compile": True, "dataset": "openwebtext", "dtype": "bfloat16",
        "batch_size": batch, "block_size": 1024, "eval_iters": 3,
        "eval_interval": 20, "log_interval": 2, "max_iters": 60,
        "n_layer": 12, "n_head": 12, "n_embd": 768, "dropout": 0, "bias": False,
        "gradient_accumulation_steps": tokens // (1024 * batch), "init_from": "scratch",
        "learning_rate": 0.0006, "warmup_iters": 2000, "weight_decay": 0.1,
        "beta1": 0.9, "beta2": 0.95, "grad_clip": 1.0, "device": "cuda",
        "decay_lr": True, "eval_only": False,
    }
    if (
        meta["revision"] != reference.REVISION
        or meta.get("ablations")
        or meta["tokens_per_update"] != tokens
    ):
        raise ValueError(f"Unexpected nanoGPT workload in {training}")
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"Expected {key}={value} in {training}")
    with (training / "curve.csv").open() as file:
        rows = list(csv.DictReader(file))
    if [int(row["step"]) for row in rows] != [0, 20, 40, 60] or [
        int(row["tokens"]) for row in rows
    ] != [step * tokens for step in (0, 20, 40, 60)]:
        raise ValueError(f"Missing nanoGPT evaluation in {training}")
    losses = [float(row["val_loss"]) for row in rows]
    seconds = float(rows[-1]["train_seconds"]) - float(rows[1]["train_seconds"])
    if not all(math.isfinite(float(row["train_loss"])) for row in rows):
        raise ValueError(f"Nonfinite training estimate in {training}")
    if not all(map(math.isfinite, losses)) or not 0 < seconds < math.inf:
        raise ValueError(f"Invalid loss or time in {training}")
    speed = 40 * tokens / seconds
    if not math.isclose(speed, meta["steady_train_tokens_per_second"]):
        raise ValueError(f"Timing mismatch in {training}")
    # reference.py already uses a synchronized wall clock around the updates.
    return [f"{seconds:.6f}", "", round(speed), "", *losses]


def check_native(log, model, batch, tokens):
    count = tokens // (1024 * batch)
    if model in FOX_OPTIONS:
        flags = FOX_OPTIONS[model]
        fields = {
            "preset": "Gpt2", "start": 0, "dropout": 0, "seed": 1337,
            "replicas": 1, "batch_size": batch, "microbatches": count,
            "tokens_per_update": tokens, "parameters": 124373760,
            "context": 1024, "width": 768, "heads": 12, "layers": 12,
            "vocabulary": 50304, "steps": 60, "eval_interval": 20,
            "bf16": True, "fused_attention": True,
            "fused_layer_norm": True, "online_loss": True,
            "bf16_residual": "-bf16-residual" in flags,
            "tanh_gelu": "-tanh-gelu" in flags, "eval_iters": 3,
            "shard_optimizer": False,
        }
        patterns = [
            rf"\({key} {str(value).lower() if isinstance(value, bool) else value}\)"
            for key, value in fields.items()
        ]
        estimates = re.findall(r"^validation step=\d+ train=(\S+)", log, re.M)
        if len(estimates) != 4 or not all(math.isfinite(float(x)) for x in estimates):
            raise ValueError(f"Missing or nonfinite training estimate for {model}")
    else:
        patterns = [
            rf"batch_size B={batch} \* seq_len T=1024 \* num_processes=1 "
            rf"and total_batch_size={tokens}\b",
            rf"grad_accum_steps={count}\b", r"\| gelu_fusion\s+\| 2\s+\|",
            r"\| precision\s+\| BF16\s+\|", r"\| num_parameters\s+\| 124475904\s+\|",
            r"\| val_max_steps\s+\| 3\s+\|", r"\| recompute\s+\| 0\s+\|",
            r"\| warmup iterations\s+\| 2001\s+\|", r"\| zero_stage\s+\| 0\s+\|",
            r"\| use_master_weights\s+\| enabled\s+\|",
        ]
    for pattern in patterns:
        if not re.search(pattern, log):
            raise ValueError(f"{model} output missing {pattern!r}")


def measure(args, directory, model, batch, tokens):
    if model == "nanogpt":
        return nanogpt(args, directory, batch, tokens)
    variant = "fox" if model in FOX_OPTIONS else model
    cmd = llmc.command(args, variant, batch, tokens)
    cmd.extend(FOX_OPTIONS.get(model, ()))
    seconds, wall, losses = llmc.measure(variant, llmc.run(cmd, directory))
    check_native((directory / "run.log").read_text(errors="replace"), model, batch, tokens)
    return [f"{seconds:.6f}", f"{wall:.6f}", round(40 * tokens / seconds),
            round(40 * tokens / wall), *losses]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fox", "nanogpt", "llmc", "corpus", "output"):
        parser.add_argument("--" + arg, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--batch-size", type=int, choices=BATCHES)
    parser.add_argument("--trials", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    llmc.prepare(args.corpus, args.output / "data")
    with (args.output / "compare.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([
            "trial", "position", "model", "batch_size", "microbatches",
            "tokens_per_update", "train_s", "wall_check_s", "tokens_per_s",
            "wall_check_tokens_per_s", "val_0", "val_20", "val_40", "val_60",
        ])
        for trial, position, batch, tokens, model in schedule():
            if trial > args.trials or args.batch_size not in (None, batch):
                continue
            directory = args.output / f"r{trial}-b{batch}-{model}"
            print("Starting", directory.name, flush=True)
            result = measure(args, directory, model, batch, tokens)
            print(directory.name, result[2], "tokens/s", flush=True)
            writer.writerow([
                trial, position, model, batch, tokens // (batch * 1024), tokens, *result,
            ])
            out.flush()


if __name__ == "__main__":
    main()
