"""Run the FineWeb Muon comparison or convert saved trainer logs to CSV."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess

ORDERS = {
    1337: [None, "0.025", "0.015", "0.0075", "0.01"],
    1338: ["0.025", "0.0075", None, "0.01", "0.015"],
}
ARGS = """-cuda -fineweb-shards 1 -sequential -batch-size 16
          -gradient-accumulation-steps 4 -steps 1000 -schedule-steps 1000
          -warmup-steps 40 -eval-interval 200 -eval-iters 80
          -eval-batches-per-call 4 -log-interval 25
          -fused-attention -fused-layer-norm -online-loss""".split()
FLAGS = "--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"


def parse(path, seed, rate):
    log = path.read_text()
    if f"(seed {seed})" not in log or "(parameters 124373760)" not in log:
        raise ValueError(f"Wrong trial in {path}")
    muon = re.search(r"\(muon_lr (\S+)\)", log)
    if (muon.group(1) if muon else None) != rate:
        raise ValueError(f"Wrong optimizer or learning rate in {path}")
    times = dict(re.findall(r"^update step=(\d+) .*?training_s=(\S+)", log, re.M))
    first = float(times["1"])
    matches = re.findall(
        r"^validation step=(\d+) train=\S+ val=(\S+) elapsed_s=(\S+) training_s=(\S+)",
        log, re.M,
    )
    if [int(step) for step, *_ in matches] != list(range(0, 1001, 200)):
        raise ValueError(f"Incomplete validation curve in {path}")
    for step, loss, elapsed, training in matches:
        tokens = int(step) * 65536
        if not math.isfinite(float(loss)) or float(training) > float(elapsed):
            raise ValueError(f"Invalid measurement at step {step} in {path}")
        if step != "0" and times[step] != training:
            raise ValueError(f"Training timer mismatch at step {step} in {path}")
        yield [seed, "Muon" if rate else "AdamW", rate or "", step, tokens,
               loss, elapsed, training, times["1"],
               round((tokens - 65536) / (float(training) - first)) if tokens else ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--train", type=Path, help="Run a fresh process per trial")
    args = parser.parse_args()
    args.logs.mkdir(parents=True, exist_ok=True)
    data = []
    for seed, order in ORDERS.items():
        for rate in order:
            log = args.logs / f"{seed}-{rate or 'adamw'}.log"
            if args.train:
                cmd = [args.train.resolve(), *ARGS, "-seed", str(seed)]
                if rate:
                    cmd.extend(["-muon-lr", rate])
                env = dict(os.environ, XLA_FLAGS=FLAGS,
                           CUDA_CACHE_PATH=str(log.resolve().with_suffix(".cuda")))
                with log.open("x") as out:
                    subprocess.run(cmd, stdout=out, env=env, check=True)
            data.extend(parse(log, seed, rate))
    with (args.logs / "curves.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["seed", "hidden_optimizer", "muon_peak", "update", "tokens",
                         "validation_nats", "elapsed_s", "training_s", "first_update_s",
                         "warm_tokens_per_s"])
        writer.writerows(data)


if __name__ == "__main__":
    main()
