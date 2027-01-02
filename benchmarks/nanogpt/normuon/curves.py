"""Extract every held-out evaluation from a full NorMuon run, including misses."""

import argparse
import csv
import hashlib
import math
import re
import sys
from pathlib import Path

from reference import SOURCE_SHA256

TOKENS = 524_288
EVALUATIONS = [*range(0, 3300, 125), 3300]
FOX = re.compile(r"^validation step=(\d+) val=(\S+) elapsed_s=(\S+) training_s=(\S+)$")
REFERENCE = re.compile(r"^step:(\d+)/3300 val_loss:(\S+) train_time:([\d.]+)s ")
PUBLISHED_SHA256 = "9e2f00546c93f20af7df2ebe5bc39d6a231fcf3f61f78ecd0ca6da2392fc77c1"


def read_trials(path, *, timed):
    curve = []
    count = 0
    for line in path.read_text().splitlines():
        match = (FOX if timed else REFERENCE).match(line)
        if not match:
            continue
        step = int(match[1])
        loss = float(match[2])
        training = float(match[4] if timed else match[3])
        elapsed = float(match[3]) if timed else None
        if (
            step != EVALUATIONS[len(curve)]
            or not math.isfinite(loss)
            or loss < 0
            or not math.isfinite(training)
            or training < 0
            or (curve and training <= curve[-1][2])
            or (timed and (not math.isfinite(elapsed) or elapsed < training))
            or (timed and curve and elapsed <= curve[-1][3])
        ):
            raise ValueError(f"{path} has an invalid evaluation at {line!r}")
        curve.append((step, loss, training, elapsed))
        if step == EVALUATIONS[-1]:
            count += 1
            yield count, curve
            curve = []
    if curve or not count:
        raise ValueError(f"{path} needs complete 3300-update logs")


def report(out, *, name, path, reference_gpus=None):
    if reference_gpus is None:
        headers = re.findall(r"^speedrun (.*)$", path.read_text(), re.MULTILINE)
        if len(headers) != 1:
            raise ValueError(f"{path} needs one Fox run header")
        fields = dict(re.findall(r"(\w+)=(\S+)", headers[0]))
        gpus = int(fields["replicas"])
        if (
            int(fields["tokens_per_update"]) != TOKENS
            or int(fields["eval_tokens"]) != 10_485_760
            or int(fields["steps"]) != 3300
            or gpus <= 0
            or gpus * int(fields["batch"]) * int(fields["accumulation"]) * 1024
            != TOKENS
        ):
            raise ValueError(f"{path} uses a different training or validation batch")
        timed = True
    else:
        gpus = reference_gpus
        timed = name == "torch"
        if timed:
            if f"reference_sha256 {SOURCE_SHA256}" not in path.read_text().splitlines():
                raise ValueError(f"{path} needs a log from reference.py")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != PUBLISHED_SHA256:
            raise ValueError(f"{path} does not match the published results")
    trials = list(read_trials(path, timed=timed))
    if len(trials) != (1 if timed else 10):
        raise ValueError(f"{path} has an unexpected trial count")
    for trial, curve in trials:
        first = next((row for row in curve if row[1] <= 3.28), None)
        result = "miss"
        if first is not None:
            step, _, training, _ = first
            result = f"step {step} in {training * gpus / 3600:.6f} training GPU-h"
        warm = TOKENS * (3300 - 125) / (curve[-1][2] - curve[1][2])
        print(
            f"{name} trial {trial} first at or below 3.28: {result}, {warm:,.0f} warm targets/s",
            file=sys.stderr,
        )
        for step, loss, training, elapsed in curve:
            out.writerow(
                [name, trial, gpus, step, TOKENS * step, loss, training, elapsed]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published", type=Path, help="ten-trial upstream log on eight H200s"
    )
    parser.add_argument("--torch", type=Path, help="single B300 reference console log")
    parser.add_argument(
        "--fox",
        nargs=2,
        metavar=("NAME", "PATH"),
        action="append",
        default=[],
        help="a Fox log with 524288 targets per update",
    )
    args = parser.parse_args()
    if not (args.published or args.torch or args.fox):
        parser.error("supply at least one log")
    seen = {"published", "torch"}
    for name, _ in args.fox:
        if name in seen:
            parser.error(f"duplicate or reserved run name {name}")
        seen.add(name)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "run",
            "trial",
            "gpus",
            "step",
            "targets",
            "validation",
            "training_s",
            "elapsed_s",
        ]
    )
    if args.published:
        report(out, name="published", reference_gpus=8, path=args.published)
    if args.torch:
        report(out, name="torch", reference_gpus=1, path=args.torch)
    for name, path in args.fox:
        report(out, name=name, path=Path(path))


if __name__ == "__main__":
    main()
