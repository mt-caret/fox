"""Time one GPU, one process using all GPUs and one process per GPU on a single host."""

import argparse
import csv
import re
from pathlib import Path

import llmc

MODES = ("fox", "fox-local", "fox-workers", "llmc", "llmc-workers")


def check_configuration(directory, mode, gpus, batch, microbatches, tokens, *, gelu=2):
    """Catch an unintended single-rank build or a per-rank/global batch mix-up."""
    log = (directory / "run.log").read_text(errors="replace")
    if mode.startswith("fox"):
        expected = (
            rf"\(replicas {gpus}\)", rf"\(batch_size {gpus * batch}\)",
            rf"\(microbatches {microbatches}\)", rf"\(tokens_per_update {tokens}\)",
        )
    else:
        expected = (
            (rf"batch_size B={batch} \* seq_len T=1024 \* num_processes={gpus} "
            rf"and total_batch_size={tokens}\b"),
            rf"grad_accum_steps={microbatches}\b",
            rf"\| gelu_fusion\s+\| {gelu}\s+\|",
        )
    for pattern in expected:
        if not re.search(pattern, log):
            raise ValueError(f"Expected {pattern!r} in {directory / 'run.log'}")


def command(args, mode, batch, tokens, directory, *, gelu=2, devices_per_process=1):
    n = args.replicas
    devices = ",".join(map(str, range(n)))
    if mode.startswith("fox"):
        windows = batch if mode == "fox" else n * batch
        cmd = llmc.command(args, "fox", windows, tokens)
        if mode == "fox-local":
            return [*cmd, "-devices", devices]
        if mode == "fox-workers":
            group = [] if devices_per_process == 1 else ["--devices-per-process", devices_per_process]
            return [
                "openxla-run", "--devices", devices, *group, "--timeout-seconds", 600, "--",
                *cmd, "-distributed",
            ]
        return cmd
    # llm.c's -b is per rank. Fox's -batch-size is global.
    cmd = llmc.command(args, f"llmc-ge{gelu}", batch, tokens)
    if mode == "llmc-workers":
        launcher = Path(__file__).with_name("llmc-workers")
        return ["bash", launcher, n, directory, args.llmc_multi, *cmd[1:]]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("fox", "llmc", "llmc-multi", "output", "corpus"):
        parser.add_argument("--" + option, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--replicas", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--batch-size", type=int, choices=(12, 64))
    parser.add_argument("--trials", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    llmc.prepare(args.corpus, args.output / "data")
    # Driver compilation of NCCL can exceed 30 seconds. Give both trainers a single
    # empty cache for this experiment. Startup is excluded from all measured windows.
    cuda_cache = args.output / "cuda"
    cuda_cache.mkdir()
    with (args.output / "scaling.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([
            "trial", "position", "mode", "gpus", "windows_per_gpu", "microbatches",
            "tokens_per_update", *llmc.METRICS,
        ])
        for trial in range(args.trials):
            # Over five trials each mode appears in every position at each batch size.
            batches = (12, 64) if trial % 2 == 0 else (64, 12)
            for batch in batches:
                if args.batch_size and batch != args.batch_size:
                    continue
                tokens = 491520 if batch == 12 else 524288
                for pos in range(len(MODES)):
                    mode = MODES[(pos + trial) % len(MODES)]
                    gpus = 1 if mode in ("fox", "llmc") else args.replicas
                    microbatches = tokens // (1024 * batch * gpus)
                    assert microbatches * 1024 * batch * gpus == tokens
                    directory = args.output / f"r{trial + 1}-b{batch}-{mode}"
                    cmd = command(args, mode, batch, tokens, directory)
                    result = llmc.metrics(
                        mode.split("-")[0], tokens, cmd, directory, cuda_cache=cuda_cache
                    )
                    check_configuration(directory, mode, gpus, batch, microbatches, tokens)
                    writer.writerow([
                        trial + 1, pos + 1, mode, gpus, batch, microbatches, tokens, *result,
                    ])
                    out.flush()


if __name__ == "__main__":
    main()
