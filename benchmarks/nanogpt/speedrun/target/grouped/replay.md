# Reproduce a row

A single process drives one NVIDIA B300 SXM6 AC at a 1,100 W limit.
The host used 16 cores of a Xeon 6776P and driver 580.196.07.
Every row in [runs.csv](runs.csv) starts with a fresh CUDA cache.
The reported elapsed clock starts inside the trainer. It covers reading
and verifying cached data, initialization, compilation, training and
evaluation. It excludes building Fox, downloading input files and
allocating the machine. The training clock includes the input pipeline,
staging and training recompilations. It pauses for evaluations.
The warm rate uses all work on the training clock after update 25.

For the ordinary runs, combine the sparse decoder in
[#272](https://github.com/mt-caret/fox/pull/272) with the momentum option in
[#266](https://github.com/mt-caret/fox/pull/266). The shell commands below
start in the checkout containing this report. Use the same dataset
cache and locked dependencies as the [earlier decoder](../README.md#reproduce-a-measurement).
Prepare FineWeb with [the cache command](https://github.com/mt-caret/fox/pull/263)
before starting the timer.

```sh
set -eu
report="$PWD/benchmarks/nanogpt/speedrun/target/grouped"
git fetch origin \
  729aaf9baa966a2aa8b0dbc7e67ffa59b6facc84 \
  c3aa8892cc42f8abd8906beb3bda9d8b6615ff01
git worktree add --detach ../speedrun-memory 729aaf9
cd ../speedrun-memory
git merge --no-edit c3aa889
test "$(git rev-parse 'HEAD^{tree}')" = 228577dd78953502667c2d84bd893c6626818a4a
dune build --profile release example/gpt/speedrun/train.exe
```

For runs with `-ngram-prefetch` and ordinary rows, use the
[early lookup branch](https://github.com/mt-caret/fox/pull/273).
Start each checkout from the directory containing this report.

```sh
set -eu
report="$PWD/benchmarks/nanogpt/speedrun/target/grouped"
git fetch origin \
  335212dd431c83a1a451cb96141df4cf2aba598c \
  c3aa8892cc42f8abd8906beb3bda9d8b6615ff01
git worktree add --detach ../speedrun-lookup 335212d
cd ../speedrun-lookup
git merge --no-edit c3aa889
test "$(git rev-parse 'HEAD^{tree}')" = 312cfe63aeb8508c25dbb9e255d87405d2fc0673
dune build --profile release example/gpt/speedrun/train.exe
```

For the `-copy-rows 2` experiment, build the
[paired copy head](https://github.com/mt-caret/fox/pull/274).

```sh
set -eu
report="$PWD/benchmarks/nanogpt/speedrun/target/grouped"
git fetch origin \
  4aa3411e95d7312c2124473de2c6bd653b85635b \
  c3aa8892cc42f8abd8906beb3bda9d8b6615ff01
git worktree add --detach ../speedrun-pair 4aa3411
cd ../speedrun-pair
git merge --no-edit c3aa889
test "$(git rev-parse 'HEAD^{tree}')" = 4c4fbd8f197abb5473ef6d5d980d31cab722ed14
dune build --profile release example/gpt/speedrun/train.exe
```

For rows with a table, fetch the
[short-track ID normalization map](https://github.com/KellerJordan/modded-nanogpt/blob/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short/norm_map_pr375.npy)
and save it as `norm_map_pr375.npy`. Only the lookup keys use these IDs.
The training and validation targets keep the original tokenization.

```sh
python3 - <<'PY'
import hashlib
from pathlib import Path

import numpy as np

ids = np.load("norm_map_pr375.npy", allow_pickle=False)
if ids.shape != (50304,) or ids.dtype != np.int32:
    raise ValueError("Unexpected vocabulary map")
data = ids.astype("<u2").tobytes()
if hashlib.sha256(data).hexdigest() != "a158302e1052244c6e3241e77240cf86a8308f52b7daa52c25e43eee5c8c5133":
    raise ValueError("Unexpected normalization IDs")
Path("gramcodes.bin").write_bytes(data)
PY
```

Set `OPENXLA_LIBRARY` and `OPENXLA_GPU_PLUGIN` to the installed
[adapter](https://github.com/mt-caret/ocaml-openxla/tree/43379a3ca06ea461a5a8bab6bdb0b0cfc320aaf1)
and [CUDA plugin](https://github.com/mt-caret/ocaml-openxla/tree/d323f93a28e8315197dbd4183d262e79df7fecf3)
used here. Keep the seed, schedule and precision flags from the
manifest. Changing compiler version, reductions or fusion choices
can change the loss curve, even from the same initialization.

```sh
run=memory-8m-k4-g8-2650-1337
context=1024  # Use 2048 for rows with -context 2048.
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OCAMLRUNPARAM=b,s=1M
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"
export CUDA_CACHE_PATH="$(mktemp -d)"
python3 - "$report/runs.csv" "$run" >"$run.log" <<'PY'
import csv, shlex, subprocess, sys
manifest, name = sys.argv[1:]
with open(manifest) as f:
    row = next(r for r in csv.DictReader(f) if r["run"] == name)
tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True)
if tree.strip() != row["tree"]:
    raise SystemExit(f"Expected source tree {row['tree']}")
subprocess.run(["_build/default/example/gpt/speedrun/train.exe", *shlex.split(row["arguments"])], check=True)
PY
python3 "$report/../../extract.py" --context "$context" --run "$run" "$run.log" >"$run.csv"
```

To check the published results or change the loss threshold with Python 3,
run these commands in the same directory as this file.

```sh
python3 ../summarize.py --directory . | diff -u summary.csv -
python3 ../summarize.py --directory . --target 3.4
```
