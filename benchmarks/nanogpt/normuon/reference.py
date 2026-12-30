"""Time one local run of the pinned upstream NorMuon program on a single GPU."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SOURCE_SHA256 = "47e903491d27df014a04151826261ba076c45120bc76623878065a2979623e54"
VALIDATION = re.compile(r"^step:(\d+)/3300 val_loss:(\S+) train_time:([.\d]+)s ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trainer",
        type=Path,
        help="file containing the first 423 lines of the published log",
    )
    args = parser.parse_args()
    if hashlib.sha256(args.trainer.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error("unexpected trainer, see the extraction instructions in README.md")
    data = Path("data/fineweb10B")
    if len(list(data.glob("fineweb_train_*.bin"))) != 18 or not list(
        data.glob("fineweb_val_*.bin")
    ):
        parser.error(f"expected 18 training shards and the validation file in {data}")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=1",
        str(args.trainer),
    ]
    print("reference_sha256", SOURCE_SHA256, flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(
            os.environ,
            CUDA_CACHE_PATH=f"{scratch}/cuda",
            TORCHINDUCTOR_CACHE_DIR=f"{scratch}/inductor",
            TRITON_CACHE_DIR=f"{scratch}/triton",
            PYTHONUNBUFFERED="1",
            TORCHINDUCTOR_COMPILE_THREADS="8",
        )
        run(command, env)


def run(command, env):
    start = time.monotonic()
    last_step = None
    with subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as trainer:
        for line in trainer.stdout:
            match = VALIDATION.match(line)
            if match:
                last_step = int(match[1])
                print(
                    f"validation step={last_step} val={match[2]} "
                    f"elapsed_s={time.monotonic() - start:.6f} training_s={match[3]}",
                    flush=True,
                )
            else:
                print(line, end="", flush=True)
        if trainer.wait():
            raise SystemExit(trainer.returncode)
    if last_step != 3300:
        raise SystemExit(f"trainer exited after evaluation {last_step}, expected 3300")


if __name__ == "__main__":
    main()
