"""Collect and compare complete full-vocabulary Tiny Shakespeare epochs."""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

WINDOW = 4096
WINDOWS = 72
BUDGETS = {
    # (layers, model) -> (all parameters, parameters active per token)
    (2, "moe"): (1_091_315_712, 589_572_096),
    (2, "active"): (589_539_328, 589_539_328),
    (2, "total"): (1_091_282_944, 1_091_282_944),
    (28, "moe"): (16_375_728_128, 2_828_650_496),
    (28, "active"): (2_827_765_760, 2_827_765_760),
    (28, "total"): (16_374_843_392, 16_374_843_392),
    (28, "wide"): (16_378_189_824, 16_378_189_824),
}
FIELDS = (
    "experiment",
    "trial",
    "device",
    "layers",
    "model",
    "total",
    "active",
    "seed",
    "checkpoint",
    "cache_experts",
    "batch",
    "lr",
    "step",
    "tokens",
    "validation_ce",
    "training_s",
    "steady_s",
    "wall_s",
    "resident_gib",
    "steady_tokens_per_s",
)


def parse(path):
    header, split, device = {}, {}, None
    updates, scores = [], []
    for line in path.read_text().splitlines():
        fields = dict(pair.split("=", 1) for pair in line.split() if "=" in pair)
        if line.startswith("DeepSeekMoE "):
            if header:
                raise ValueError(f"Multiple runs in {path}")
            header = fields
            device = line.removeprefix("DeepSeekMoE ").split(" layers=")[0]
        elif line.startswith("training_windows="):
            split = fields
        elif line.startswith("step="):
            (scores if "validation_ce" in fields else updates).append(fields)
    model = header.get("model", "moe")
    layers = int(header.get("layers", 0))
    if (
        header.get("time") != str(WINDOW)
        or header.get("seed") not in ("42", "43", "44")
        or (int(header["total"]), int(header["active"])) != BUDGETS.get((layers, model))
        or (model != "moe" and header.get("cache_experts") != "false")
        or split.get("training_windows") != str(WINDOWS)
        or split.get("validation_windows") != "8"
    ):
        raise ValueError(f"Expected one of seeds 42–44 and a complete epoch in {path}")
    # The original checkpoint comparison predates batch and cache flags.
    batch = int(header.get("batch", "1"))
    checkpoint = {"true": "recompute", "false": "none"}.get(
        header["checkpoint"], header["checkpoint"]
    )
    if (
        batch not in (1, 2, 4, 8)
        or checkpoint not in ("none", "recompute", "save-products")
        or header.get("cache_experts", "false") not in ("true", "false")
        or not 0 < float(header["lr"]) < math.inf
        or int(split.get("updates", len(updates))) != len(updates)
        or [int(u["step"]) for u in updates] != list(range(1, WINDOWS // batch + 1))
        or not all(math.isfinite(float(u["objective"])) for u in updates)
    ):
        raise ValueError(f"Incomplete training or unsupported settings in {path}")
    windows = [int(p["step"]) * batch for p in scores]
    # A batch of eight cannot hit all multiples of twelve windows.
    intervals = (8, 24) if batch == 8 else (12,)
    if not any(windows == list(range(0, WINDOWS + 1, i)) for i in intervals):
        raise ValueError(f"Unexpected validation schedule in {path}")
    last_steady = last_training = last_wall = -1.0
    for point in scores:
        step = int(point["step"])
        target_count = step * batch * WINDOW
        steady = float(point["steady_s"])
        training = float(point["training_s"])
        wall = float(point["wall_s"])
        # With eight windows per update we can score after step one, which
        # still contributes no steady time because it includes compilation.
        steady_ok = steady == 0 if step <= 1 else steady > last_steady
        if (
            int(point["tokens"]) != target_count
            or not math.isfinite(float(point["validation_ce"]))
            or not 0 <= steady <= training <= wall < math.inf
            or not steady_ok
            or training <= last_training
            or wall <= last_wall
        ):
            raise ValueError(f"Invalid validation at step {step} in {path}")
        last_steady, last_training, last_wall = steady, training, wall
        speed = ""
        if step * batch == WINDOWS:
            speed = round((target_count - batch * WINDOW) / steady)
        yield [
            path.parent.name,
            path.stem,
            device,
            layers,
            model,
            header["total"],
            header["active"],
            header["seed"],
            checkpoint,
            header.get("cache_experts", "false"),
            batch,
            header["lr"],
            step,
            target_count,
            point["validation_ce"],
            point["training_s"],
            point["steady_s"],
            point["wall_s"],
            updates[step - 1]["resident_gib"] if step else "",
            speed,
        ]


def collect(directory):
    paths = sorted(directory.glob("*/*.log"))
    if not paths:
        raise ValueError(f"No experiment/trial.log files under {directory}")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    for path in paths:
        writer.writerows(parse(path))


def report(path, target):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for row in csv.DictReader(f):
            groups[row["experiment"]][row["trial"]].append(row)
    # Compare at the same number of targets even if one trial scores less often.
    runs = [run for trials in groups.values() for run in trials.values()]
    if not runs:
        raise ValueError(f"No validation curves in {path}")
    common = set.intersection(*({int(p["tokens"]) for p in run} for run in runs))
    print(f"First cross-entropy at or below {target:g} nats per DeepSeek token")
    print("Shared validation points", sorted(common))
    print(
        "experiment       hits   final_ce  tokens/s   GiB   final_s    hit_tokens  warm_s   hit_s"
    )
    for name, trials in groups.items():
        final, reached = [], []
        settings = (
            "device",
            "layers",
            "model",
            "total",
            "active",
            "checkpoint",
            "cache_experts",
            "batch",
            "lr",
        )
        if len({tuple(run[0][k] for k in settings) for run in trials.values()}) > 1:
            raise ValueError(f"Mixed configurations under {name}")
        for points in trials.values():
            if (
                not points[-1]["steady_tokens_per_s"]
                or int(points[-1]["tokens"]) != WINDOWS * WINDOW
            ):
                raise ValueError(f"Incomplete validation curve for {name}")
            final.append(points[-1])
            for p in points:
                if int(p["tokens"]) in common and float(p["validation_ce"]) <= target:
                    reached.append(p)
                    break

        def median(rows, field):
            return statistics.median(float(p[field]) for p in rows)

        hits = f"{len(reached)}/{len(final)}"
        line = (
            f"{name:16s} {hits:5s} {median(final, 'validation_ce'):9.6f}"
            f" {median(final, 'steady_tokens_per_s'):9,.0f}"
            f" {median(final, 'resident_gib'):6.2f} {median(final, 'wall_s'):8.4f}"
        )
        if len(reached) == len(final):
            line += (
                f" {median(reached, 'tokens'):12,.0f}"
                f" {median(reached, 'steady_s'):7.4f} {median(reached, 'wall_s'):8.4f}"
            )
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect").add_argument("directory", type=Path)
    summary = commands.add_parser("report")
    summary.add_argument("path", type=Path)
    summary.add_argument("--target", type=float, default=9.0)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.directory)
    else:
        report(args.path, args.target)
