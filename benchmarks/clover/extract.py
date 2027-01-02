"""Extract the first and steady CloverLM updates from reference-size trainer logs."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

TOKENS = 524_288
PARAMETERS = 4_026_219_820


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    text = path.read_text()

    def field(key):
        values = re.findall(rf"\({key} ([^()\s]+)\)", text)
        verify(len(values) == 1, f"expected one {key} in {path}")
        return values[0]

    for key, value in {
        "parameters": PARAMETERS,
        "layers": 29,
        "context": 1024,
        "heads": 28,
        "kv_heads": 7,
        "vocabulary": 32000,
        "batch_size": 512,
        "updates": 590000,
        "tokens_per_update": TOKENS,
        "total_tokens": TOKENS * 590000,
        "fused_attention": "true",
        "online_loss": "true",
        "shard_optimizer": "true",
    }.items():
        verify(field(key) == str(value), f"unexpected {key} in {path}")

    gpus = int(field("replicas"))
    batch = int(field("micro_batch_size"))
    accumulation = int(field("microbatches"))
    precision = field("precision")
    remat = field("remat")
    verify(precision in {"Bfloat16", "Quartet"}, "unexpected training precision")
    verify(remat in {"true", "false"}, "unexpected checkpoint setting")
    verify(
        min(gpus, batch, accumulation) > 0 and gpus * batch * accumulation == 512,
        "invalid batch",
    )

    vals = re.findall(r"\(validation\s+\(step (\d+)\)\s+\(loss ([^()]+)\)\)", text)
    train = re.findall(
        r"\(train\s+\(step (\d+)\)\s+\(loss ([^()]+)\)\s+"
        r"\(learning_rate ([^()]+)\)\s+\(tokens_per_second ([^()]+)\)\)",
        text,
    )
    verify(
        len(vals) == len(train) == 2
        and vals[0][0] == "0"
        and train[0][0] == "1"
        and vals[1][0] == train[1][0]
        and 1 < int(train[1][0]) < 200,
        f"expected a complete short run in {path}",
    )
    for row in vals + train:
        for v in row[1:]:
            verify(math.isfinite(float(v)) and float(v) > 0, f"invalid value {v}")
    for step, _, rate, _ in train:
        expected = 0.003 * (0.001 + 0.999 * (int(step) - 1) / 2000)
        verify(math.isclose(float(rate), expected), "unexpected learning rate")

    steps = int(train[-1][0])
    first = TOKENS / float(train[0][3])
    steady = float(train[-1][3])
    train_time = first + TOKENS * (steps - 1) / steady
    return {
        "precision": precision,
        "gpus": gpus,
        "micro_batch": batch,
        "accumulation": accumulation,
        "remat": remat,
        "steps": steps,
        "training_targets": steps * TOKENS,
        "validation_targets": gpus * batch * 1024,
        "initial_validation": float(vals[0][1]),
        "final_validation": float(vals[1][1]),
        "first_train_loss": float(train[0][1]),
        "last_train_loss": float(train[1][1]),
        "first_update_s": round(first, 3),
        "steady_update_s": round(TOKENS / steady, 4),
        "steady_tokens_per_s": round(steady),
        "steady_tokens_per_s_per_gpu": round(steady / gpus),
        "train_gpu_hours": round(gpus * train_time / 3600, 5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    rows = [read(p) for p in parser.parse_args().logs]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
