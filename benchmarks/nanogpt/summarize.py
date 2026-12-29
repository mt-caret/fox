"""Compare a complete Fox training log with the upstream runner's CSV file."""

import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

TARGET = 1.4697
TOKENS = 64 * 256


def read_fox(log):
    first_update = None
    rows = []
    text = log.read_text(errors="replace")
    for key, value in (("batch_size", 64), ("context", 256), ("eval_iters", 200)):
        if f"({key} {value})" not in text:
            raise ValueError(f"Expected {key}={value} in {log}")
    for line in text.splitlines():
        if line.startswith("update step=1 "):
            first_update = float(line.split("training_s=")[1])
        if line.startswith("validation "):
            fields = dict(item.split("=") for item in line.split()[1:])
            rows.append(
                {
                    "step": int(fields["step"]),
                    "train_loss": float(fields["train"]),
                    "val_loss": float(fields["val"]),
                    "wall_seconds": float(fields["elapsed_s"]),
                    "train_seconds": float(fields["training_s"]),
                }
            )
    if first_update is None:
        raise ValueError(f"Missing first update in {log}")
    return first_update, rows


def read_reference(directory):
    meta = json.loads((directory / "summary.json").read_text())
    config = meta["config"]
    if (
        meta.get("ablations")
        or config["batch_size"] != 64
        or config["block_size"] != 256
        or config["gradient_accumulation_steps"] != 1
        or config["eval_iters"] != 200
    ):
        raise ValueError("Expected the standard Shakespeare configuration")
    with (directory / "curve.csv").open() as file:
        rows = [
            {
                "step": int(row["step"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "wall_seconds": float(row["wall_seconds"]),
                "train_seconds": float(row["train_seconds"]),
            }
            for row in csv.DictReader(file)
        ]
    return meta["first_update_seconds"], rows


def summarize(rows):
    if [row["step"] for row in rows] != list(range(0, 5001, 250)):
        raise ValueError("Expected 21 evaluations from step 0 through step 5000")
    for row in rows:
        if not all(math.isfinite(x) for x in row.values()):
            raise ValueError(f"Non-finite measurement at step {row['step']}")
    for prev, row in itertools.pairwise(rows):
        if not (
            prev["wall_seconds"] < row["wall_seconds"]
            and prev["train_seconds"] < row["train_seconds"]
        ):
            raise ValueError("Expected strictly increasing timings")
    first = next((r for r in rows if r["val_loss"] <= TARGET), None)
    steady = rows[-1]["train_seconds"] - rows[1]["train_seconds"]
    return {
        "best_loss": min(row["val_loss"] for row in rows),
        "first_step": first["step"] if first else None,
        "first_seconds": first["wall_seconds"] if first else None,
        "seconds_at_1750": rows[7]["wall_seconds"],
        "total_seconds": rows[-1]["wall_seconds"],
        "tokens_per_second": (5000 - 250) * TOKENS / steady,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", type=Path, help="Fox log or reference directory"
    )
    args = parser.parse_args()
    results = []
    for path in args.runs:
        first, rows = read_reference(path) if path.is_dir() else read_fox(path)
        result = summarize(rows)
        print(json.dumps(dict(run=str(path), first_update_seconds=first, **result)))
        results.append(result)
    if len(results) > 1:
        print(
            json.dumps(
                {
                    "runs": len(results),
                    "hits": sum(r["first_step"] is not None for r in results),
                    "median_seconds_at_1750": statistics.median(
                        r["seconds_at_1750"] for r in results
                    ),
                    "median_tokens_per_second": statistics.median(
                        r["tokens_per_second"] for r in results
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
