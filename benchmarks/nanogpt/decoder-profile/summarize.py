"""Summarize the 12-block FineWeb decoder on one GPU, using only Python's stdlib."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_log(path):
    lines = path.read_text().splitlines()

    def records(prefix):
        return [dict(re.findall(r"(\w+)=(\S+)", s)) for s in lines if s.startswith(prefix)]

    (config,) = records("speedrun ")
    for architecture in records("architecture="):
        config.update(architecture)
    updates = records("update ")
    validations = records("validation ")
    check(len(updates) >= 2 and validations, "need two updates and a validation result")
    first, last = updates[-2:]
    validation = validations[-1]
    steps, accumulation = int(config["steps"]), int(config["accumulation"])
    batch, tokens = int(config["batch"]), int(config["tokens_per_update"])
    check(int(last["step"]) == int(validation["step"]) == steps, "incomplete run")
    check(0 < int(first["step"]) < steps, "invalid training interval")
    check(float(first["training_s"]) < float(last["training_s"]), "invalid training time")
    check(config["replicas"] == "1" and config["bias"] == "true", "expected one GPU and bias")
    check(accumulation >= 2 and steps >= 2, "need two steps and two microbatches per step")
    check(tokens == batch * 1024 * accumulation, "expected a 1024-token context")
    return config, {
        "batch": batch,
        "accumulation": accumulation,
        "steps": steps,
        "tokens_per_update": tokens,
        "start_step": int(first["step"]),
        "start_training_s": float(first["training_s"]),
        "end_training_s": float(last["training_s"]),
        "elapsed_s": float(validation["elapsed_s"]),
        "val_nats": float(validation["val"]),
    }


def scan_hlo(folder, batch):
    # Look up actual XLA fusion numbers from output shapes in this build. Backend
    # numbering changes between executables, even for identical decoder layers.
    files = list(folder.glob("*pmap_scan*gpu_after_optimizations.txt"))
    check(len(files) == 1, f"expected a single optimized training scan in {folder}")
    (path,) = files
    hlo = path.read_text()
    report = path.with_name(path.stem + "-memory-usage-report.txt").read_text()
    total = re.search(r"Total bytes: (\d+)", report)
    check(total, f"missing total bytes for {path}")
    memory = int(total[1])
    packed = 'name = "qkv_forward"' in hlo
    names = {"qkv_forward": "qk", "qkv_backward": "qk_grad"}
    for name, shape, args in re.findall(r"^  %([\w.]+) = (.*?) fusion\((.*?)\)", hlo, re.MULTILINE):
        if name.startswith("input_reduce_fusion") and re.search(
            r"f32\[\d+,(?:2304|3,6,128)\]|bf16\[(?:2304|3,6,128)\]", shape
        ):
            group = "qkv_bias"
        elif f"f32[{batch},1024,6]" in shape:
            group = "qk_grad" if "loop_sqrt_fusion" in args or "divide" in name else "qk"
        elif name.startswith("input_concatenate_fusion") and re.match(
            rf"bf16\[{batch},1024,(?:2304|3,6,128)\]", shape
        ):
            group = "qk" if ",3,6,128]" in shape else "qk_grad"
        else:
            continue
        names[name.replace(".", "_")] = group
    return memory, packed, names


def kernels(path):
    events = []
    with path.open() as source:
        for row in source:
            start, stop, _, kind, _, name = row.rstrip("\n").split("\t")
            if kind == "K":
                start, stop = int(start), int(stop)
                check(0 < start < stop, f"invalid timestamps for {name}")
                events.append((start, stop - start, name))
    return sorted(events)


def classify(window, names, packed):
    # A loss-to-loss interval contains one backward and the next forward pass.
    # The last normalization brackets the vocabulary head on both sides.
    rms_back = [i for i, (_, _, k) in enumerate(window) if k.startswith("rms_norm_backward")]
    rms_fwd = [i for i, (_, _, k) in enumerate(window) if k.startswith("rms_norm_forward")]
    check(len(rms_back) == len(rms_fwd) == 26, "expected 26 RMS normalizations per pass")
    first, last = rms_back[0], rms_fwd[-1]
    times, counts = Counter(), Counter()
    for i, (_, duration, name) in enumerate(window):
        gemm = name.startswith("nvjet_") or "gemm" in name.lower()
        if i == 0:
            group = "loss"
        elif i < first or i > last:
            group = "head_gemm" if gemm else "head_other"
        elif name in names:
            group = names[name]
        elif gemm:
            group = "body_gemm"
        elif "cudnn" in name:
            group = "attention"
        elif name.startswith("rms_norm_"):
            group = "rms"
        else:
            group = "other"
        counts[group] += 1
        times[group] += duration
    expected = {
        "attention": 48,
        "head_gemm": 3,
        "body_gemm": 144,
        "qk": 12 if packed else 48,
        "qk_grad": 12 if packed else 48,
        "qkv_bias": 24 if packed else 18,
    }
    for key, count in expected.items():
        check(counts[key] == count, f"{key}: expected {count} launches, got {counts[key]}")
    return times


def loss_windows(events, log, *, skip_steps):
    """Yield in-update intervals between consecutive microbatch losses."""
    anchors = [i for i, (_, _, k) in enumerate(events) if k == "sparse_loss"]
    count = log["accumulation"]
    check(
        len(anchors) == count * log["steps"],
        f"expected {count * log['steps']} sparse loss launches, got {len(anchors)}",
    )
    for i in range(skip_steps * count, len(anchors) - 1):
        if (i + 1) % count:  # Exclude optimizer, evaluation and gaps between updates.
            yield events[anchors[i] : anchors[i + 1]]


def extract(trace):
    name, separator, directory = trace.partition("=")
    check(name and separator and directory, "use NAME=DIRECTORY for each capture")
    path = Path(directory).resolve()
    _, log = read_log(path / "run.log")
    folder = path / "hlo"
    if not folder.is_dir():
        folder = path.parent.parent / "hlo" / path.name
    memory, packed, groups = scan_hlo(folder, log["batch"])
    events = kernels(path / "activities.tsv")
    totals, windows = Counter(), 0
    for window in loss_windows(events, log, skip_steps=1):
        totals.update(classify(window, groups, packed))
        windows += 1
    result = {
        "name": name,
        **log,
        "scan_bytes": memory,
        "windows": windows,
        "kernel_ns": dict(sorted(totals.items())),
    }
    metadata = path / "result.json"
    if metadata.exists():
        manifest = json.loads(metadata.read_text())
        result.update(executable_sha256=manifest["sha"], adapter_sha256=manifest["adapter_sha"])
    return result


def report(runs):
    print("| Run | Tokens/s | Wall ms | Elapsed s | Scan GiB | Val nats |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for run in runs:
        steps = run["steps"] - run["start_step"]
        seconds = run["end_training_s"] - run["start_training_s"]
        rate = steps * run["tokens_per_update"] / seconds
        wall = 1000 * seconds / (steps * run["accumulation"])
        print(
            f"| {run['name']} | {rate:,.0f} | {wall:.2f} | {run['elapsed_s']:.2f} "
            f"| {run['scan_bytes'] / 2**30:.2f} | {run['val_nats']:.5f} |"
        )
    body = ("qk", "qk_grad", "qkv_bias", "attention", "body_gemm", "rms")
    head = ("head_gemm", "loss", "head_other")
    print()
    print("| Run | QK | QK grad | QKV bias | SDPA | Body GEMMs | RMS |")
    print("| --- " + "| ---: " * len(body) + "|")
    for run in runs:
        n = run["windows"] * 1e6
        ns = run["kernel_ns"]
        check(set(body + head + ("other",)) == ns.keys(), "unknown kernel group")
        cells = " | ".join(f"{ns[k] / n:.2f}" for k in body)
        print(f"| {run['name']} | {cells} |")
    print()
    print("| Run | Head GEMMs | Loss | Other head | Head total | Remaining kernels | All kernels |")
    print("| --- " + "| ---: " * 6 + "|")
    for run in runs:
        n = run["windows"] * 1e6
        ns = run["kernel_ns"]
        parts = [ns[k] for k in head]
        parts.extend([sum(parts), ns["other"], sum(ns.values())])
        cells = " | ".join(f"{x / n:.2f}" for x in parts)
        print(f"| {run['name']} | {cells} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture",
        nargs="+",
        metavar="NAME=DIRECTORY",
        help="read a run log, kernel trace and HLO dump for each case",
    )
    parser.add_argument("--json", action="store_true", help="write timing data as JSON")
    args = parser.parse_args()
    try:
        if args.capture:
            runs = [extract(trace) for trace in args.capture]
        else:
            runs = json.loads((HERE / "measurements.json").read_text())
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(runs, indent=2))
    else:
        report(runs)


if __name__ == "__main__":
    main()
