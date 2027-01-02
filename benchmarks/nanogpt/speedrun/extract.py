"""Read FineWeb validation curves and preserve the distinction between predictors."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

VALIDATION = re.compile(
    r"^(validation|averaged) step=(\d+) val=(\S+) elapsed_s=(\S+) training_s=(\S+)$"
)
MIXTURE = re.compile(r"^(suffix|averaged_suffix) step=(\d+) val=(\S+)$")
UPDATE = re.compile(
    r"^update step=(\d+) loss=(\S+) tokens=(\d+) accumulation=(\d+) rate_scale=\S+ tokens_per_s=\S+ training_s=(\S+)$"
)


def check(condition, path, issue):
    if not condition:
        raise ValueError(f"{path}: {issue}")


def rows(path, *, stopped=None, context=1024):
    text = path.read_text()
    headers = re.findall(r"^speedrun (.*)$", text, re.MULTILINE)
    check(len(headers) == 1, path, "expected one speedrun header")
    fields = dict(re.findall(r"(\w+)=(\S+)", headers[0]))
    batch, replicas, steps, evaluation, seed = (
        int(fields[k]) for k in ("batch", "replicas", "steps", "eval_tokens", "seed")
    )
    check(context > 0, path, "expected a positive context")
    micro = batch * replicas * context
    last_step = steps if stopped is None else stopped
    if stopped is not None:
        check(
            0 < stopped < steps, path, "expected an early stop before the scheduled end"
        )
    check(
        min(batch, replicas, steps, evaluation) > 0 and evaluation % micro == 0,
        path,
        "invalid run dimensions",
    )
    check(
        ("train_tokens" in fields) != ("tokens_per_update" in fields),
        path,
        "expected one token budget",
    )
    tokens = {0: (0, 0.0)}
    training_loss = {}
    auxiliary = None
    previous = None
    averaged = False
    for line in text.splitlines():
        stamp = UPDATE.match(line)
        if stamp:
            step, n, accum = map(int, stamp.group(1, 3, 4))
            train = float(stamp[5])
            last, (prior, clock) = next(reversed(tokens.items()))
            check(
                last < step <= last_step
                and n % micro == 0
                and accum > 0
                and n - prior >= micro * (accum + step - last - 1)
                and math.isfinite(float(stamp[2]))
                and math.isfinite(train)
                and train > clock,
                path,
                f"invalid update {line}",
            )
            if "tokens_per_update" in fields:
                check(
                    n
                    == step * int(fields["tokens_per_update"])
                    == step * accum * micro,
                    path,
                    "wrong number of targets",
                )
            tokens[step] = n, train
            training_loss[step] = float(stamp[2])
            continue
        suffix = MIXTURE.match(line)
        if suffix:
            check(auxiliary is None, path, "unpaired suffix score")
            auxiliary = (suffix[1], int(suffix[2]), float(suffix[3]))
            continue
        m = VALIDATION.match(line)
        if not m:
            continue
        kind, step = m[1], int(m[2])
        loss, elapsed, train = map(float, m.group(3, 4, 5))
        check(
            not averaged
            and step == next(reversed(tokens))
            and all(map(math.isfinite, (loss, elapsed, train)))
            and loss >= 0
            and 0 <= train <= elapsed,
            path,
            f"invalid score {line}",
        )
        if previous is None:
            check(
                step == 0 and train == 0 and kind == "validation",
                path,
                "expected initial evaluation",
            )
        else:
            old, clock, wall = previous
            check(train >= clock and elapsed > wall, path, "nonmonotonic clocks")
            if kind == "averaged":
                check(
                    step == old == steps,
                    path,
                    "only a final weight average may repeat a step",
                )
                averaged = True
            else:
                check(step > old, path, "unordered validation")
        n, logged = tokens[step]
        check(
            averaged or logged == train, path, "training time changed during validation"
        )
        combined = ""
        if auxiliary is not None:
            label, i, combined = auxiliary
            expected = "averaged_suffix" if averaged else "suffix"
            check(
                label == expected
                and i == step
                and math.isfinite(combined)
                and combined >= 0,
                path,
                "invalid suffix score",
            )
            auxiliary = None
        warm = ""
        if step > 25 and not averaged:
            check(25 in tokens, path, "missing warm-up checkpoint")
            count, seconds = tokens[25]
            warm = round((n - count) / (train - seconds))
        yield {
            "seed": seed,
            "gpus": replicas,
            "eval_targets": evaluation,
            "scheduled_updates": steps,
            "step": step,
            "targets": n,
            "weights": "average" if averaged else "current",
            "loss": loss,
            "suffix": combined,
            "training_s": train,
            "elapsed_s": elapsed,
            "after_25_targets_per_s": warm,
            "last_update_loss": "" if averaged else training_loss.get(step, ""),
        }
        previous = step, train, elapsed
    check(
        previous is not None and previous[0] == last_step and auxiliary is None,
        path,
        "incomplete training run",
    )
    if "train_tokens" in fields and stopped is None:
        check(
            tokens[steps][0] == int(fields["train_tokens"]),
            path,
            "schedule total differs from log",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", nargs=2, metavar=("NAME", "PATH"), action="append", default=[]
    )
    p.add_argument(
        "--stopped",
        nargs=3,
        metavar=("NAME", "PATH", "FINAL_UPDATE"),
        action="append",
        default=[],
    )
    p.add_argument(
        "--context", type=int, default=1024, help="targets per row in all input logs"
    )
    args = p.parse_args()
    if not args.run and not args.stopped:
        p.error("provide at least one --run or --stopped log")
    seen = set()
    records = []
    logs = [(name, path, None) for name, path in args.run]
    logs.extend((name, path, int(n)) for name, path, n in args.stopped)
    for name, path, stopped in logs:
        if name in seen:
            p.error(f"duplicate name {name}")
        values = list(rows(Path(path), stopped=stopped, context=args.context))
        if len({row["suffix"] != "" for row in values}) != 1:
            p.error(f"inconsistent suffix coverage for {name}")
        records.extend(dict(run=name, **row) for row in values)
        seen.add(name)
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
