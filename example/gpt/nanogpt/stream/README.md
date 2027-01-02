# Stream training batches with Async

This example trains a two-layer, width-64 nanoGPT on bytes. It uses the
[Async package](../../../../async/README.md) to overlap token reads, logging
and checkpoint writes with training. The larger character-level
[Shakespeare example](../README.md) uses a different vocabulary and model.

## Run and resume

Start at the Fox root with the [CPU backend](../../../../README.md#openxla-runtime)
and `fox_async` installed. The input is a headerless file of little-endian
uint16 IDs between 0 and 255. Use any text file with at least 33 bytes.
For example, use the same source text as the character-level trainer.

```sh
curl -fsSLo tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt
echo '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed  tinyshakespeare.txt' | sha256sum -c -
python3 - <<'PY'
from pathlib import Path
data = Path("tinyshakespeare.txt").read_bytes()
tokens = bytearray(2 * len(data))
tokens[::2] = data
Path("tokens.u16").write_bytes(tokens)
PY

opam exec -- dune build example/gpt/nanogpt/stream/stream.exe
train=_build/default/example/gpt/nanogpt/stream/stream.exe
"$train" tokens.u16 -steps 16 -checkpoint first.fox > part.jsonl
"$train" tokens.u16 -steps 48 -resume first.fox -checkpoint last.fox >> part.jsonl
"$train" tokens.u16 -steps 48 -checkpoint full.fox > full.jsonl
cmp part.jsonl full.jsonl
cmp last.fox full.fox
```

Each line reports the one-based update number and its training loss.
`-steps` is the final update number. Resuming from step 16 with
`-steps 48` runs 32 more updates. The trainer always saves the final
update if you set `-checkpoint`. Use `-every N` for intermediate saves.

Keep the same input file, model, precision and device configuration when
resuming. For CUDA, use the [CUDA wrapper](../README.md) and add `-cuda`
to each run. This selects BF16 projections. GPU reductions and autotuning
can change low bits between processes. The byte comparisons above are
intended for CPU.

## What the loop keeps

- The reader forms random batches of four 33-token windows. Two batches
  fit in its byte budget. Every ID is checked before the update runs.
- A checkpoint records the state, seed and number of completed updates.
  The next zero-based batch index equals that number. Prefetched batches
  can be discarded and recreated from the seed and index.
- The new loss download starts before the loop waits for the previous one.
  At a checkpoint, the loop waits for that step's loss and for any
  previous save. The new save retains its own view of the weights and
  moments before the next update donates them. A pending save can prevent
  in-place reuse.
- File input and checkpoint writes run off the scheduler. Compilation and
  JIT submission are synchronous. At shutdown the loop drains the final
  loss and save.
