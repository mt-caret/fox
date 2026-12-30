"""Compare FP8 attention projections in the 12-block decoder on one B300."""

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from summarize import check, kernels, loss_windows, read_log

HERE = Path(__file__).resolve().parent
MODES = {("off", "off"): "Base", ("full", "off"): "QKV", ("full", "full"): "Both"}
EXPECTED = {
    "architecture": "default",
    "parameters": "162354816",
    "batch": "64",
    "accumulation": "8",
    "steps": "50",
    "eval_tokens": "1572864",
    "optimizer": "normuon12",
    "record_rates": "true",
    "fp8_updates": "3300",
    "fp8_head": "full",
    "fp8_mlp": "full",
    "dscale": "64",
    "unbounded_down": "false",
    "lagged": "false",
}


def group(name):
    # cuBLAS names in the recorded B300 build. Check the counts in every window.
    if name.startswith("nvjet_qqtst_"):
        return "fp8"
    if name.startswith("nvjet_tst_"):
        return "bf16"
    if name.startswith("_ZN8cublasLt19splitKreduce"):
        return "split_k"
    if name in ("qkv_forward", "qkv_backward"):
        return "packed"
    if "cudnn" in name:
        return "sdpa"
    return "other"


def measure(path):
    config, log = read_log(path / "run.log")
    for key, value in EXPECTED.items():
        check(config[key] == value, f"{path}: expected {key}={value}")
    check(log["start_step"] == 25, f"{path}: expected the interval of updates 26–50")
    check(all(map(math.isfinite, log.values())), f"{path}: nonfinite metrics")
    precision = config["fp8_qkv"], config["fp8_project"]
    check(precision in MODES, f"{path}: unexpected projection settings {precision}")
    mode = MODES[precision]
    events = kernels(path / "activities.tsv")
    times = Counter()
    windows = 0
    for window in loss_windows(events, log, skip_steps=log["start_step"]):
        counts = Counter()
        for _, duration, name in window:
            key = group(name)
            times[key] += duration
            counts[key] += 1
        check(counts["fp8"] + counts["bf16"] == 147, f"{path}: unexpected GEMM names")
        check(
            counts["fp8"] == {"Base": 75, "QKV": 111, "Both": 147}[mode],
            f"{path}: unexpected FP8 GEMM count",
        )
        check(counts["packed"] == 24 and counts["sdpa"] == 48, f"{path}: unexpected attention")
        windows += 1
    return {
        "mode": mode,
        "seed": int(config["seed"]),
        "tokens_per_update": log["tokens_per_update"],
        "start_step": log["start_step"],
        "end_step": log["steps"],
        "start_training_s": log["start_training_s"],
        "end_training_s": log["end_training_s"],
        "elapsed_s": log["elapsed_s"],
        "val_nats": log["val_nats"],
        "windows": windows,
        **{
            key + "_ns": times[key] for key in ("fp8", "bf16", "split_k", "packed", "sdpa", "other")
        },
    }


def summarize(row):
    steps = int(row["end_step"]) - int(row["start_step"])
    seconds = float(row["end_training_s"]) - float(row["start_training_s"])
    n = int(row["windows"]) * 1e6

    def ms(*groups):
        return sum(int(row[group + "_ns"]) for group in groups) / n

    return (
        steps * int(row["tokens_per_update"]) / seconds,
        1000 * seconds / steps,
        float(row["elapsed_s"]),
        float(row["val_nats"]),
        ms("fp8", "bf16", "split_k"),
        ms("packed"),
        ms("sdpa"),
        ms("other"),
    )


def report(rows):
    seeds = [row["seed"] for row in rows if row["mode"] == "Base"]
    expected = Counter((seed, mode) for seed in seeds for mode in MODES.values())
    found = Counter((row["seed"], row["mode"]) for row in rows)
    check(seeds and found == expected, "each seed needs a matching Base, QKV and Both run")
    print(
        "| Run | Tokens/s | Update ms | Elapsed s | Val nats | GEMMs | Packed QKV | SDPA | Other |"
    )
    print("| --- " + "| ---: " * 8 + "|")
    for mode in MODES.values():
        samples = [summarize(row) for row in rows if row["mode"] == mode]
        rate, update, elapsed, loss, *kernels_ms = map(median, zip(*samples))
        gpu = " | ".join(f"{x:.2f}" for x in kernels_ms)
        print(f"| {mode} | {rate:,.0f} | {update:.2f} | {elapsed:.2f} | {loss:.5f} | {gpu} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs="+", help="run directories with CUPTI traces")
    parser.add_argument("--csv", action="store_true", help="print one CSV row per run")
    args = parser.parse_args()
    try:
        if args.capture:
            rows = [measure(path) for path in args.capture]
        else:
            with (HERE / "projections.csv").open() as f:
                rows = list(csv.DictReader(f))
        if args.csv:
            writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        else:
            report(rows)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
