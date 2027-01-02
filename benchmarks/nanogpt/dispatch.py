"""Compare loops, worker counts and PJRT launch threads on four local GPUs."""

import argparse
import csv
from pathlib import Path

import llmc
import scaling

TOKENS = 491_520
GROUPS = {
    "local": ("host", "scan", "host-threaded", "scan-threaded"),
    "workers": ("scan", "host"),
    "llmc": ("ge1", "ge2"),
    "pairs": ("scan", "host"),
}


def schedule(group, trials):
    variants = GROUPS[group]
    order = (0, 1, 3, 2) if len(variants) == 4 else (0, 1)
    for trial in trials:
        for position, offset in enumerate(order, 1):
            yield trial, position, variants[(offset + trial - 1) % len(variants)]


def command(args, group, variant, directory):
    if group == "llmc":
        return scaling.command(
            args, "llmc-workers", 12, TOKENS, directory, gelu=int(variant[-1])
        )
    mode = "fox-local" if group == "local" else "fox-workers"
    trainer = args.host if variant.startswith("host") else args.scan
    cmd = scaling.command(
        argparse.Namespace(**vars(args), fox=trainer),
        mode,
        12,
        TOKENS,
        directory,
        devices_per_process=2 if group == "pairs" else 1,
    )
    return [
        "env",
        f"PJRT_GPU_ENABLE_ASYNC_DISPATCH={int(variant.endswith('threaded'))}",
        f"XLA_FLAGS=--xla_autotune_cache_dir={args.output / (group + '-tuning')}",
        *cmd,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("host", "scan", "corpus", "llmc-multi", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS, action="append")
    parser.add_argument("--trials", type=int, choices=range(1, 5))
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.replicas = 4
    args.llmc = args.llmc_multi
    args.output.mkdir(parents=True)
    groups = args.group or GROUPS
    if "llmc" in groups:
        llmc.prepare(args.corpus, args.output / "data")
    cache = args.output / "cuda"
    cache.mkdir()
    with (args.output / "dispatch.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["group", "trial", "position", "variant", *llmc.METRICS])
        for group in groups:
            (args.output / (group + "-tuning")).mkdir()
            trials = (2, 1, 4, 3) if group == "local" else (1, 2, 3, 4)
            count = args.trials or (3 if group == "llmc" else 4)
            for trial, position, variant in schedule(group, trials[:count]):
                directory = args.output / f"{group}-{trial}-{variant}"
                cmd = command(args, group, variant, directory)
                family = "llmc" if group == "llmc" else "fox"
                result = llmc.metrics(family, TOKENS, cmd, directory, cuda_cache=cache)
                scaling.check_configuration(
                    directory,
                    family,
                    4,
                    12,
                    10,
                    TOKENS,
                    gelu=int(variant[-1]) if group == "llmc" else 2,
                )
                writer.writerow([group, trial, position, variant, *result])
                out.flush()


if __name__ == "__main__":
    main()
