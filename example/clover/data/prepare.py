"""Prepare the raw uint16 streams used by the Fox CloverLM example."""

import argparse
import hashlib
from importlib.metadata import version
import itertools
from pathlib import Path
import platform
import tempfile
import urllib.request

import numpy as np


VOCABULARY = 32_000
EOT = 14_199
SHARD = (
    "datasets/gvlassis/ClimbMix10M/resolve/4973e91b605ed0ba184b309b69f3952ebb391036/"
    "data/train-00000-of-00060.parquet",
    "cecc3dc31f8125ad4c956695c91dd960f75c9400ee1f94bead8123df2344f89c",
)
VOCAB = (
    "gvlassis/tokenmonster/resolve/ea9992dc3aabe35f9a0a32c368ad8f46f26e3f54/"
    "englishcode-32000-strict-nocapcode-v1-eot%3D14199.vocab",
    "ea4e189baae1cc2afbd93f58e042ab79af3624959fd2894c310fb1106d241ddf",
)
SERVER = (
    "alasdairforsythe/tokenmonster/resolve/c15c899a0a993450e32b6cbd61143f937b0acd4b/"
    "binaries/linux_x86_64/tokenmonsterserver",
    "4c2435e6b812b843e46ea7b35b68668019f5fc6f7d422746db2903f98829e3e6",
)


def fetch(cache, name, source):
    path = cache / name
    url, expected = source
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as work:
            temp = Path(work) / name
            with urllib.request.urlopen("https://huggingface.co/" + url, timeout=120) as src:
                with temp.open("xb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
            verify(temp, expected)
            temp.replace(path)
    else:
        verify(path, expected)
    return path


def verify(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"unexpected SHA256 for {path}: {actual}")


def write_stream(directory, name, chunks):
    count = 0
    with (directory / name).open("xb") as out:
        for ids in chunks:
            if ids.ndim != 1 or ids.dtype != np.uint16:
                raise ValueError(f"{name} needs a one-dimensional uint16 stream")
            if ids.size and int(ids.max()) >= VOCABULARY:
                raise ValueError(f"out-of-vocabulary ID in {name} at or after token {count}")
            ids.astype("<u2", copy=False).tofile(out)
            count += ids.size
    if count < 2:
        raise ValueError(f"{name} needs at least one input and one label")
    print(f"{name} {count:,} tokens", flush=True)


def convert(directory, source):
    import torch

    for split in ("train", "val"):
        path = source / f"{split}_X.pt"
        x = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if not isinstance(x, torch.Tensor) or x.dtype != torch.uint16 or x.ndim != 1:
            raise ValueError(f"expected a flat torch.uint16 tensor in {path}")
        chunks = (part.numpy() for part in x.split(8 << 20))
        write_stream(directory, split + ".bin", chunks)
        del x


def encode(tokenizer, batches, documents):
    eot = np.array([EOT], dtype=np.uint16)
    remaining = documents
    for batch in itertools.islice(batches, documents // 512):
        texts = batch.column(0).to_pylist()
        for ids in tokenizer.tokenize(texts):
            yield ids
            yield eot
            remaining -= 1
    if remaining:
        raise ValueError("incomplete ClimbMix shard")


def sample(directory, cache):
    import pyarrow.parquet as pq
    import tokenmonster

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("the pinned TokenMonster server requires x86-64 Linux")
    if version("tokenmonster") != "1.1.12":
        raise RuntimeError("install tokenmonster==1.1.12 to match the pinned server")
    shard = fetch(cache, "sample.parquet", SHARD)
    vocab = fetch(cache, "clover.vocab", VOCAB)
    server = fetch(cache, "tokenmonsterserver", SERVER)
    server.chmod(0o700)
    tokenmonster.set_local_directory(str(cache))
    tokenizer = tokenmonster.load(str(vocab))
    try:
        if len(tokenizer) != VOCABULARY:
            raise ValueError("unexpected vocabulary size")
        # Keep document boundaries intact. Reserve the next 4,096 documents for validation.
        batches = pq.ParquetFile(shard).iter_batches(512, columns=["text"])
        for split, documents in (("train", 65_536), ("val", 4_096)):
            write_stream(directory, split + ".bin", encode(tokenizer, batches, documents))
    finally:
        # The vocabulary releases its server-side handle on destruction.
        del tokenizer
        tokenmonster.disconnect()


def prepare(dest, build):
    if dest.exists():
        raise FileExistsError(f"choose a new output directory, {dest} already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        output = Path(work) / "output"
        output.mkdir()
        build(output)
        output.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    local = commands.add_parser("convert", help="convert the authors' two .pt files offline")
    local.add_argument("source", type=Path)
    local.add_argument("dest", type=Path)
    small = commands.add_parser("sample", help="fetch one shard and run the pinned TokenMonster binary")
    small.add_argument("dest", type=Path)
    small.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "convert":
        prepare(args.dest, lambda out: convert(out, args.source))
    else:
        prepare(args.dest, lambda out: sample(out, args.cache.resolve()))


if __name__ == "__main__":
    main()
