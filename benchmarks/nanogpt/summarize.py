"""Compare Fox training logs and upstream nanoGPT runs for the same workload."""

import argparse
import csv
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

TARGET = 1.4697


def read_fox(log):
    first_call = None
    rows = []
    text = log.read_text(errors="replace")
    config = {k: int(v) for k, v in re.findall(r"\((\w+)\s+(-?\d+)\)", text)}
    # The original Shakespeare trainer did not print a preset or split lengths.
    preset = re.search(r"\(preset\s+(\w+)\)", text)
    if preset and preset[1] not in ("Shakespeare", "Gpt2"):
        raise ValueError(f"Unknown preset {preset[1]}")
    config["gpt2"] = bool(preset and preset[1] == "Gpt2")
    flags = dict(re.findall(r"\((\w+)\s+(true|false)\)", text))
    config["dtype"] = "bfloat16" if flags.pop("bf16") == "true" else "float32"
    group = config.get("updates_per_call", 1)
    first_steps = min(group, config.get("log_interval", group), config["eval_interval"])
    if first_steps < 1:
        raise ValueError("Expected positive update and reporting intervals")
    config["first_call_updates"] = first_steps
    # Log calls drain pending losses, so their positions affect throughput.
    config["settings"] = (
        config.get("replicas", 1),
        config.get("local_replicas"),
        group,
        config.get("eval_batches_per_call", 1),
        frozenset(k for k, v in flags.items() if v == "true"),
        tuple(re.findall(r"^update step=(\d+) ", text, re.M)),
    )
    device = re.search(r'\(device\s+("[^"]+"|[^()\s]+)\)', text)
    config["device"] = device[1].strip('"') if device else None
    for line in text.splitlines():
        if not line.startswith(("update ", "validation ")):
            continue
        if line.startswith("update ") and first_call is not None:
            continue
        fields = dict(item.split("=") for item in line.split()[1:])
        if line.startswith("update "):
            if int(fields["step"]) != first_steps:
                raise ValueError(f"Expected first training report at step {first_steps}")
            first_call = float(fields["training_s"])
        else:
            rows.append(
                {
                    "step": int(fields["step"]),
                    "train_loss": float(fields["train"]),
                    "val_loss": float(fields["val"]),
                    "wall_seconds": float(fields["elapsed_s"]),
                    "train_seconds": float(fields["training_s"]),
                }
            )
    if first_call is None:
        raise ValueError(f"Missing first training report in {log}")
    return first_call, rows, config


def read_reference(directory):
    meta = json.loads((directory / "summary.json").read_text())
    if meta.get("ablations"):
        raise ValueError("Expected a reference run without ablations")
    config = meta["config"]
    if config["compile"] is not True:
        raise ValueError("Expected a torch.compile reference run")
    if config["dataset"] not in ("shakespeare_char", "openwebtext"):
        raise ValueError(f"Unknown dataset {config['dataset']}")
    with (directory / "curve.csv").open() as file:
        rows = [
            {
                "step": int(row["step"]),
                "tokens": int(row["tokens"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "wall_seconds": float(row["wall_seconds"]),
                "train_seconds": float(row["train_seconds"]),
            }
            for row in csv.DictReader(file)
        ]
    return meta["first_update_seconds"], rows, {
        "gpt2": config["dataset"] == "openwebtext",
        "dtype": config["dtype"],
        "device": meta.get("gpu"),
        "settings": (meta.get("revision"), meta.get("torch"), config["log_interval"]),
        "width": config["n_embd"],
        "heads": config["n_head"],
        "layers": config["n_layer"],
        "train_tokens": meta.get("corpus_tokens", {}).get("train"),
        "validation_tokens": meta.get("corpus_tokens", {}).get("val"),
        "batch_size": config["batch_size"],
        "context": config["block_size"],
        "microbatches": config["gradient_accumulation_steps"],
        "tokens_per_update": meta.get("tokens_per_update"),
        "eval_iters": config["eval_iters"],
        "steps": config["max_iters"],
        "eval_interval": config["eval_interval"],
    }


def summarize(rows, config):
    # Early Shakespeare logs predate accumulation and the explicit token count.
    batch = config["batch_size"]
    context = config["context"]
    microbatches = config.get("microbatches", 1)
    tokens = batch * context * microbatches
    reported = config.get("tokens_per_update")
    if min(batch, context, microbatches) <= 0:
        raise ValueError("Expected positive batch size, context and microbatches")
    if reported is not None and reported != tokens:
        raise ValueError(f"Expected {tokens} tokens per update, found {reported}")
    gpt2 = config["gpt2"]
    shape = context, config["width"], config["heads"], config["layers"]
    if shape != ((1024, 768, 12, 12) if gpt2 else (256, 384, 6, 6)):
        raise ValueError("Model dimensions do not match the preset")
    steps, interval = config["steps"], config["eval_interval"]
    batches = config["eval_iters"]
    if min(steps, interval, batches) <= 0:
        raise ValueError("Expected positive step and evaluation counts")
    schedule = batch, microbatches, steps, interval, batches
    if not gpt2 and schedule != (64, 1, 5000, 250, 200):
        raise ValueError("Expected the standard Shakespeare configuration")
    expected = [*range(0, steps, interval), steps]
    if len(rows) < 3 or [row["step"] for row in rows] != expected:
        raise ValueError("Expected a full run with at least two evaluation intervals")
    if rows[0]["train_seconds"] != 0:
        raise ValueError("Expected zero training time at step zero")
    for row in rows:
        if not all(math.isfinite(x) and x >= 0 for x in row.values()):
            raise ValueError(f"Invalid measurement at step {row['step']}")
        if "tokens" in row and row["tokens"] != tokens * row["step"]:
            raise ValueError(f"Inconsistent token count at step {row['step']}")
    for prev, row in itertools.pairwise(rows):
        elapsed = row["wall_seconds"] - prev["wall_seconds"]
        active = row["train_seconds"] - prev["train_seconds"]
        # Fox prints the four timestamps to six decimal places.
        if elapsed <= 0 or active <= 0 or active > elapsed + 2e-6:
            raise ValueError(f"Inconsistent timings at step {row['step']}")
    result = {"best_loss": min(row["val_loss"] for row in rows)}
    if gpt2:
        result.update(
            tokens_per_update=tokens, steady_from_step=rows[1]["step"], last_step=steps
        )
    else:
        first = next((r for r in rows if r["val_loss"] <= TARGET), None)
        result.update(
            first_step=first["step"] if first else None,
            first_seconds=first["wall_seconds"] if first else None,
            seconds_at_1750=rows[7]["wall_seconds"],
        )
    steady = rows[-1]["train_seconds"] - rows[1]["train_seconds"]
    result["total_seconds"] = rows[-1]["wall_seconds"]
    result["tokens_per_second"] = (steps - rows[1]["step"]) * tokens / steady
    return (gpt2, tokens, config["dtype"], steps, interval, batches), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", type=Path, help="Fox log or reference directory"
    )
    args = parser.parse_args()
    if len({p.resolve() for p in args.runs}) != len(args.runs):
        parser.error("Each run must be supplied only once")
    results = []
    workload = None
    corpus = None
    variants = set()
    for path in args.runs:
        try:
            reference = path.is_dir()
            read = read_reference if reference else read_fox
            first, rows, config = read(path)
            current, result = summarize(rows, config)
            if not 0 < first <= rows[1]["train_seconds"]:
                raise ValueError("Invalid first training call time")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        if workload is not None and current != workload:
            parser.error(
                "Match the preset, precision, tokens per update and evaluation schedule"
            )
        workload = current
        lengths = config.get("train_tokens"), config.get("validation_tokens")
        if None not in lengths:
            if corpus is not None and corpus != lengths:
                parser.error("Runs have different train or validation split lengths")
            corpus = lengths
        engine = "nanoGPT" if reference else "Fox"
        variants.add(
            (engine, config["device"], config["batch_size"], config["settings"])
        )
        first_steps = config.get("first_call_updates", 1)
        if first_steps == 1:
            result["first_update_seconds"] = first
        else:
            result.update(first_call_updates=first_steps, first_call_seconds=first)
        results.append(dict(run=str(path), engine=engine, **result))
    for result in results:
        print(json.dumps(result))
    if len(variants) > 1:
        print(
            "Showing individual runs because implementations, devices or settings differ.",
            file=sys.stderr,
        )
    elif len(results) > 1:
        gpt2 = workload[0]
        summary = {"runs": len(results)}
        if not gpt2:
            summary.update(
                hits=sum(r["first_step"] is not None for r in results),
                median_seconds_at_1750=statistics.median(
                    r["seconds_at_1750"] for r in results
                ),
            )
        summary["median_tokens_per_second"] = statistics.median(
            r["tokens_per_second"] for r in results
        )
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
