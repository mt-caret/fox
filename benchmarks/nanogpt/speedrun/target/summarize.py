"""Report the first measured crossing of a validation target on one GPU."""

import argparse
import csv
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="") as source:
        yield from csv.DictReader(source)


def check(run, condition, message):
    if not condition:
        raise ValueError(f"{run} {message}")


def observations(run, rows):
    name = run["run"]
    args = shlex.split(run["arguments"])

    def integer(option):
        return int(args[args.index(option) + 1])

    steps = integer("-steps")
    last = int(run["stopped_after"] or steps)
    gap = integer("-gap")
    context = integer("-context") if "-context" in args else 1024
    batch = integer("-batch") * context
    evaluation = batch * integer("-validation")
    check(name, integer("-devices") == 1 and 0 < last <= steps, "invalid budget")
    check(name, context > 0 and batch > 0, "invalid microbatch dimensions")
    check(name, "-validation-f32" in args, "requires Float32 scoring")
    counts = {1: integer("-accumulation")}
    for i, token in enumerate(args):
        if token == "-stage":
            start, count, *_ = args[i + 1].split(",")
            counts[int(start)] = int(count)
    targets = [0]
    for step in range(1, last + 1):
        if step in counts:
            accumulation = counts[step]
        targets.append(targets[-1] + accumulation * batch)
    points = [p for p in rows if p["weights"] == "current"]
    expected = sorted(set(range(0, last + 1, gap)) | {last})
    check(name, [int(p["step"]) for p in points] == expected, "missing evaluation")
    warm = float(run["training_at_25_s"])
    check(name, 0 < warm < math.inf and last > 25, "invalid warmup")
    training = elapsed = -1
    for p, step in zip(points, expected):
        check(
            name,
            int(p["gpus"]) == 1
            and int(p["seed"]) == integer("-seed")
            and int(p["scheduled_updates"]) == steps
            and int(p["eval_targets"]) == evaluation
            and int(p["targets"]) == targets[step],
            f"wrong workload at update {step}",
        )
        now, total = float(p["training_s"]), float(p["elapsed_s"])
        check(
            name,
            training < now <= total
            and elapsed < total
            and math.isfinite(total)
            and total - now >= elapsed - training
            and (step > 0 or now == 0),
            f"invalid timing at update {step}",
        )
        training, elapsed = now, total
        if step > 25:
            check(name, now > warm, "warmup exceeds training time")
            rate = round((targets[step] - targets[25]) / (now - warm))
            check(name, p["after_25_targets_per_s"] == str(rate), "wrong warm rate")
        else:
            check(name, not p["after_25_targets_per_s"], "rate before warmup")
        check(name, bool(p["suffix"]) == ("-score-suffix" in args), "wrong predictor")
        check(name, p["loss"] and 0 <= float(p["loss"]) < math.inf, "invalid loss")
        if p["suffix"]:
            check(name, 0 <= float(p["suffix"]) < math.inf, "invalid suffix score")
    return points


def summarize(run, rows, target):
    points = observations(run, rows)
    last = points[-1]

    def crossing(metric):
        return next((p for p in points if p[metric] and float(p[metric]) <= target), None)

    def hours(point, clock):
        return round(float(point[clock]) / 3600, 7) if point else ""

    hit = crossing("loss")
    suffix = crossing("suffix")
    return {
        "run": run["run"],
        "observed": last["step"],
        "final_loss": last["loss"],
        "final_suffix": last["suffix"],
        "eval_targets": last["eval_targets"],
        "train_targets": last["targets"],
        "warm_rate": last["after_25_targets_per_s"],
        "training_s": last["training_s"],
        "elapsed_s": last["elapsed_s"],
        "hit": hit["step"] if hit else "",
        "training_h": hours(hit, "training_s"),
        "elapsed_h": hours(hit, "elapsed_s"),
        "suffix_hit": suffix["step"] if suffix else "",
        "suffix_elapsed_h": hours(suffix, "elapsed_s"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=3.28)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if not (0 < args.target < math.inf):
        parser.error("the target must be positive and finite")
    runs = list(read(args.directory / "runs.csv"))
    curves = defaultdict(list)
    for point in read(args.directory / "curves.csv"):
        curves[point["run"]].append(point)
    if not runs or len(curves) != len(runs) or set(curves) != {r["run"] for r in runs}:
        parser.error("expected one metadata row per curve")
    results = [summarize(r, curves[r["run"]], args.target) for r in runs]
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
