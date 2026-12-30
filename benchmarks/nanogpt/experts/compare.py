"""Measure paired compact and routed FineWeb decoders on one CUDA device."""

import argparse
import csv
import math
import os
import re
import shlex
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

# Each row sets the width multiplier, expert count and total number of updates.
TRAIN = {
    "dense-budget": (2, 1, 2028),
    "compact": (1, 1, 1500),
    "routed": (2, 8, 1500),
    "dense": (2, 1, 1500),
    "routed-512": (1, 8, 1500),
    "compact-budget": (1, 1, 2196),
    "routed-512-budget": (1, 8, 1728),
}
PROFILE = ("routed", "standard", "dense", "compact", "routed-512")
TOKENS = 16 * 2 * 1024
BASE = """
    -cuda -devices 1 -batch 16 -accumulation 2 -architecture mixed -width 512
    -steps {steps} -schedule-steps {schedule} -gap {gap} -validation {validation}
    -shards 1 -seed 1337 -optimizer normuon12 -record-rates -bias -shard-local
    -validation-f32 -fp8-head full -fp8-mlp full -fp8-dscale 64 -fp8-qkv full
    -fp8-attention-output full -copy-head -fp8-updates {fp8} -tail-window {tail}
    -score-suffix -mtp-schedule-steps {schedule} -sampled-stage 1,6144
    -sampled-stage {middle},12288 -sampled-stage {last},full -sampling corrected
    -compact-mlp 1 -compact-mlp 3 -compact-mlp 5 -compact-mlp 6 -compact-mlp 8
    -compact-factor {factor} -experts {experts}
"""


def arguments(model, profile):
    factor, experts, schedule = TRAIN["routed" if model == "standard" else model]
    if profile:
        # Compress the classifier schedule. Keep the nominal 1,500-step LR schedule.
        steps, gap, validation, middle, fp8, tail = 51, 17, 2, 18, 34, 1463
    else:
        steps, gap, validation = schedule, schedule // 12, 16
        middle, fp8, tail = schedule // 2 + 1, round(schedule * 49 / 60), schedule // 6
    return BASE.format(
        steps=steps, schedule=schedule, gap=gap, validation=validation, middle=middle,
        fp8=fp8, last=fp8 + 1, tail=tail, factor=factor, experts=experts,
    ).split()


def launch(path, trainer, args, collector):
    print(path, flush=True)
    flags = "--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
    cache = path.with_suffix(".cache")
    cache.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               CUDA_CACHE_PATH=str(cache))
    env.pop("NVIDIA_TF32_OVERRIDE", None)
    if collector:
        flags += f" --xla_dump_hlo_module_re=pmap|xla_call --xla_dump_to={path}.hlo"
        flags += " --xla_dump_hlo_as_text"
        env.update(CUDA_INJECTION64_PATH=str(collector.resolve()),
                   TRACE_OUT=f"{path}.tsv", TRACE_COPIES="1")
    cmd = [str(trainer.resolve()), *args]
    path.with_suffix(".args").write_text(shlex.join(cmd))
    with path.with_suffix(".log").open("x") as log:
        start = time.monotonic()
        subprocess.run(cmd, env=dict(env, XLA_FLAGS=flags), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
        print(f"time process_s={time.monotonic() - start:.6f} status=0", file=log)


def entries(log, tag):
    return [
        dict(re.findall(r"(\w+)=(\S+)", line))
        for line in log.splitlines() if line.startswith(f"{tag} ")
    ]


def summarize(model, log, curves):
    [header] = entries(log, "speedrun")
    [architecture] = entries(log, "architecture=mixed")
    [timing] = entries(log, "time")
    [averaged] = entries(log, "averaged")
    timings = {int(x["step"]): float(x["training_s"]) for x in entries(log, "update")}
    factor, experts, n = TRAIN[model]
    # Start with five compact 512-wide layers. Add extra projections and routers.
    expected = 71_651_840 + (factor * experts - 1) * 5 * 2 * 512**2
    if experts > 1:
        expected += 5 * experts * 512
    if int(architecture["parameters"]) != expected or header["seed"] != "1337":
        raise ValueError(f"Unexpected architecture or seed for {model}")
    validation = entries(log, "validation")
    if (int(header["tokens_per_update"]) != TOKENS or int(header["eval_tokens"]) != 262144
            or timing["status"] != "0" or int(averaged["step"]) != n
            or [int(x["step"]) for x in validation] != list(range(0, n + 1, n // 12))):
        raise ValueError(f"Incomplete or mismatched run for {model}")
    for v in validation:
        step = int(v["step"])
        if not math.isfinite(float(v["val"])) or float(v["training_s"]) != timings.get(step, 0.0):
            raise ValueError(f"Inconsistent measurement for {model} at {step}")
        curves.append(dict(model=model, step=step, targets=TOKENS * step,
                           nll=v["val"], training_s=v["training_s"], elapsed_s=v["elapsed_s"]))
    # Use update-log endpoints wholly inside each classifier stage, after startup.
    edges = (0, n // 2, round(n * 49 / 60), n)
    windows = [(25 * (math.ceil(a / 25) + 1), 25 * (b // 25))
               for a, b in zip(edges, edges[1:])]
    rates = {
        f"tokens_per_s_{stage}": round(TOKENS * (b - a) / (timings[b] - timings[a]))
        for stage, (a, b) in zip(("6k", "12k", "full"), windows)
    }
    return dict(
        **curves[-1], parameters=architecture["parameters"], averaged_nll=averaged["val"],
        process_s=timing["process_s"], **rates,
    )


def updates(path):
    with path.with_suffix(".tsv").open() as f:
        events = sorted(
            (int(start), int(end), kind, size, name)
            for start, end, _, kind, size, name in csv.reader(f, delimiter="\t")
        )
    # Loss reads bracket updates. Exclude validation and any other scalar transfers.
    markers = [i for i, event in enumerate(events) if event[2:] == ("M", "4", "2")]
    for a, b in zip(markers, markers[1:]):
        kernels = []
        active = previous = 0
        for start, end, kind, _, name in events[a + 1:b]:
            if kind == "K":
                active += max(0, end - max(start, previous))
                previous = max(previous, end)
                kernels.append((name, end - start))
        count = sum(name.startswith("rms_norm_backward") for name, _ in kernels)
        if count:
            if count != 40:
                raise ValueError(f"Expected 40 RMSNorm gradients per update, saw {count}")
            yield (events[b][1] - events[a][1]) / 1e6, active / 1e6, kernels


def optimizer_products(kernels):
    # Six matrix banks, twelve Newton–Schulz steps, three products per step.
    # The classifier's weight gradient can also be scheduled after the last RMSNorm.
    # Restrict attribution to the repeated products of the following optimizer.
    last = max(i for i, (k, _) in enumerate(kernels) if k.startswith("rms_norm_backward"))
    products = [(k, t) for k, t in kernels[last + 1:]
                if "gemm" in k.lower() or "cublas" in k.lower()]
    selected = products[-216:]
    counts = Counter(name for name, _ in selected)
    if len(selected) != 216 or any(n % 12 for n in counts.values()):
        raise ValueError("Could not identify the repeated NorMuon12 products")
    return sum(t for _, t in selected) / 1e6


def profile(model, path):
    rows = list(updates(path))
    dump = path.with_suffix(".hlo")
    scans = sorted(dump.glob("*pmap_scan*after_optimizations.txt"))
    if len(scans) != 3 or len(rows) != 51:
        raise ValueError(f"Expected 3 scans and 51 updates, saw {len(scans)} and {len(rows)}")
    # Older runs dumped only the scans. Check the matrix-bank shapes when the
    # separate optimizer executable is also available.
    programs = list(dump.glob("*xla_call*after_optimizations.txt"))
    if programs:
        experts = 8 if model == "standard" else TRAIN[model][1]
        counts = []
        for program in programs:
            products = [line for line in program.read_text().splitlines()
                        if 'custom_call_target="__cublas' in line]
            counts.append((len(products), sum(f"= (bf16[{10 * experts}," in line
                                              for line in products)))
        if (216, 36) not in counts:
            raise ValueError(f"Expected 216 optimizer GEMMs including 36 compact, saw {counts}")
    for i, (classes, scan) in enumerate(zip([6144, 12288, 50304], scans)):
        hlo = scan.read_text()
        logits = f"bf16[16,1024,{classes}]"
        if not any(logits in line and "sparse_loss" in line for line in hlo.splitlines()):
            raise ValueError(f"Could not locate the {classes}-class loss in {scan}")
        memory = scan.with_name(scan.stem + "-memory-usage-report.txt")
        peak = int(re.search(r"Total bytes: (\d+)", memory.read_text())[1])
        # XLA can reorder the ordinary weight gradients and reuse kernel names.
        # Match actual ragged-dot fusions in this stage's post-optimization HLO.
        names = re.findall(
            r"%(\S+) = bf16\[8,(?:512,1024|1024,512)\].* fusion\(.*calls=%triton_ragged_dot",
            hlo,
        )
        standard = {x.replace(".", "_") for x in names}
        selected = rows[17 * i + 3:17 * (i + 1)]
        grouped = model == "standard" or TRAIN[model][1] == 8

        def kernel_ms(predicate, expected):
            result = []
            for _, _, kernels in selected:
                durations = [ns for name, ns in kernels if predicate(name)]
                if len(durations) != expected:
                    raise ValueError(f"Expected {expected} expert kernels, got {len(durations)}")
                result.append(sum(durations))
            return round(statistics.mean(result) / 1e6, 4)

        def dw(name):
            if model == "standard":
                return name in standard
            return name.startswith("grouped_outer_8_")

        yield dict(
            model=model, classes=classes,
            median_ms=round(statistics.median(t for t, _, _ in selected), 4),
            active_ms=round(statistics.mean(t for _, t, _ in selected), 4),
            grouped_forward_dx_ms=kernel_ms(lambda k: "moeGroupedMatMul" in k, 40 if grouped else 0),
            grouped_dw_ms=kernel_ms(dw, 20 if grouped else 0),
            optimizer_gemm_ms=round(statistics.mean(optimizer_products(k) for _, _, k in selected), 4),
            scan_gib=round(peak / 2**30, 4),
        )


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "profile"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trainer", type=Path)
    parser.add_argument("--fallback", type=Path)
    parser.add_argument("--collector", type=Path)
    parser.add_argument("--only", help="Run one named arm of the comparison")
    parser.add_argument("--pairs", type=int, default=1,
                        help="Repeat the 1,024-unit gradient pair, alternating order")
    parser.add_argument("--from-logs", action="store_true")
    opts = parser.parse_args()
    profiling = opts.command == "profile"
    models = PROFILE if profiling else TRAIN
    if opts.pairs < 1 or (opts.pairs > 1 and (not profiling or opts.only)):
        parser.error("Use --pairs N with profile, N positive, without --only")
    if opts.only and opts.only not in models:
        parser.error(f"Expected one of {', '.join(models)}")
    if not opts.from_logs:
        if not opts.trainer:
            parser.error("Set --trainer or use --from-logs")
        if profiling and not opts.collector:
            parser.error("Profiling needs --collector")
        if profiling and opts.only in (None, "standard") and not opts.fallback:
            parser.error("The standard-gradient control needs --fallback")
    folder = opts.directory.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    results, curves = [], []
    cases = [(1, model) for model in models]
    for pair in range(2, opts.pairs + 1):
        order = ("standard", "routed") if pair % 2 == 0 else ("routed", "standard")
        cases.extend((pair, model) for model in order)
    for pair, model in cases:
        if opts.only and model != opts.only:
            continue
        path = folder / ("" if pair == 1 else f"pair-{pair}") / model
        path.parent.mkdir(exist_ok=True)
        args = arguments(model, profiling)
        if not opts.from_logs:
            exe = opts.fallback if model == "standard" else opts.trainer
            launch(path, exe, args, opts.collector if profiling else None)
        if shlex.split(path.with_suffix(".args").read_text())[1:] != args:
            raise ValueError(f"Arguments differ for {model}")
        log = path.with_suffix(".log").read_text()
        if profiling:
            [timing] = entries(log, "time")
            scored = [int(x["step"]) for x in entries(log, "validation")]
            if timing["status"] != "0" or scored != [0, 17, 34, 51]:
                raise ValueError(f"Missing validation or incomplete profile for {model}")
            results.extend(dict(trial=pair, **row) for row in profile(model, path))
        else:
            results.append(summarize(model, log, curves))
    prefix = f"{opts.only}-" if opts.only else ""
    if curves:
        write(folder / f"{prefix}validation.csv", curves)
    write(folder / f"{prefix}{opts.command}.csv", results)


if __name__ == "__main__":
    main()
