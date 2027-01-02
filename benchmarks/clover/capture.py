"""Compare CloverLM trainer clocks, compiled scans and optional GPU 0 traces."""

import argparse
import csv
import itertools
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

from compiled import count
from extract import read


def category(name):
    name = name.lower()
    if "nccl" in name or "collective" in name:
        return "communication"
    if "compute_dot_do_o" in name or "convert_dq_to_16bits" in name:
        return "attention_backward_support"
    if name.startswith("rht_eden"):
        return "rotation_eden"
    if name.startswith("eden"):
        return "eden"
    if name.startswith("four_six"):
        return "four_six"
    if "fusion" in name:
        return "reduction_fusion" if "reduce" in name else "other_fusion"
    if "block_scaled" in name:
        return "block_scaled"
    if "fmha" in name or "sdpa" in name:
        return "attention"
    if "sparse_loss" in name:
        return "classifier_loss"
    if "gemm" in name or "nvjet" in name or "wrapped_dot" in name:
        return "other_matmul"
    return "other"


def trace(path, steps):
    # The first and last copies are for validation. The second reads the
    # loss after the first (cold) training step. Start the clock there.
    if steps < 2:
        raise ValueError("collect at least two steps to measure a warm interval")
    copies, kernels = [], []
    with path.open() as f:
        for line in f:
            begin, end, _, kind, size, name = line.rstrip().split("\t")
            begin, end = int(begin), int(end)
            if begin <= 0 or end < begin:
                raise ValueError(f"bad timestamps in {path}")
            if kind == "M" and size == "4" and name == "2":
                copies.append(begin)
            elif kind == "K":
                kernels.append((begin, end, category(name)))

    copies.sort()
    if len(copies) != steps + 2:
        raise ValueError(
            f"expected {steps + 2} loss reads in {path}, got {len(copies)}"
        )
    start, stop = copies[1], copies[-2]
    intervals = [b - a for a, b in itertools.pairwise(copies[1:-1])]
    if min(intervals) <= 0:
        raise ValueError(f"overlapping steps in {path}")

    calls, cost = Counter(), Counter()
    covered, last = 0, start
    for begin, end, group in sorted(kernels):
        if begin >= stop or end <= start:
            continue
        begin, end = max(begin, start), min(end, stop)
        calls[group] += 1
        cost[group] += end - begin
        covered += max(0, end - max(last, begin))
        last = max(end, last)

    if not calls or not (0 < covered <= stop - start):
        raise ValueError(f"missing GPU activity in {path}")

    def ms(duration):
        return round(duration / (steps - 1) / 1e6, 4)

    summary = {
        "mean_step_ms": ms(stop - start),
        "median_step_ms": round(statistics.median(intervals) / 1e6, 4),
        "kernel_union_ms": ms(covered),
        "overlap_ms": ms(cost.total() - covered),
        "outside_kernels_ms": ms(stop - start - covered),
        "kernel_calls": round(calls.total() / (steps - 1), 2),
    }
    groups = [
        {
            "group": name,
            "calls": round(calls[name] / (steps - 1), 2),
            "ms": ms(cost[name]),
        }
        for name in sorted(calls)
    ]
    return summary, groups


def measure(path, *, analyze_trace):
    run = read(path / "run.log")
    if run["micro_batch"] != 32 or run["remat"] != "false":
        raise ValueError("expected 32 sequences per replica and saved activations")
    static = count(path / "hlo")
    if static["precision"] != run["precision"]:
        raise ValueError(f"the log and HLO disagree in {path}")
    if not analyze_trace:
        return {**run, **static}, []
    timing, groups = trace(path / "activities.tsv", run["steps"])
    if not math.isclose(
        timing["mean_step_ms"], run["steady_update_s"] * 1e3, rel_tol=0.02
    ):
        raise ValueError(f"the trace and the trainer clocks disagree in {path}")
    return {**run, **static, **timing}, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--timeline",
        action="store_true",
        help="include activity and overlap from CUPTI",
    )
    modes.add_argument(
        "--groups", action="store_true", help="show CUPTI times per kernel family"
    )
    parser.add_argument("captures", nargs="+", type=Path)
    args = parser.parse_args()
    rows, seen = [], set()
    for directory in args.captures:
        name = directory.name
        if name in seen:
            parser.error(f"duplicate run name {name}")
        seen.add(name)
        row, groups = measure(directory, analyze_trace=args.timeline or args.groups)
        for entry in groups if args.groups else [row]:
            rows.append({"run": name, **entry})
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
