# Dense and routed training with the DeepSeek vocabulary

On one RTX 4090, the two-layer mixture of experts (MoE) first reached a
held-out loss of 9.0 at **10.94 seconds**. A dense model with the same
active parameter budget reached it in **8.26 seconds**. A dense model
with the same total budget took **16.89 seconds**. These are medians
over three seeds at learning rate 0.02, the faster of two rates for all
three models.

The active-budget model and the MoE crossed the threshold at the same
evaluation. The active-budget model spent less time per update. The
total-budget model took 12 more updates and each update was slower.
This short run measures early learning on one corpus. It cannot establish
pretraining efficiency.

## Holding the token stream fixed

These runs use the [DeepSeekMoE training example](../../example/deepseek_moe)
with the original 102,400-entry vocabulary. Every epoch uses 72 consecutive
4,096-target windows from Tiny Shakespeare and all eight held-out windows.
Validation measures next-token cross-entropy in nats per DeepSeek token.
The [character benchmark](README.md) uses a different vocabulary and loss
scale.

We use fused attention, Bfloat16 products, Float32 master weights, SGD with
global norm clipping at one and a single 4,096-target window per update.
All runs retain activations. The MoE caches its Bfloat16 routed weights and
uses unpadded grouped products. The dense controls convert their projections
during the compiled update. Those conversions count toward the measured
time. Only the MoE includes the auxiliary routing term during training,
and validation excludes it.

Each epoch starts at random initialization, so the models start at different
validation losses (11.56 to 11.64 nats).

**Active** matches the parameters used per token. **Total** matches the
full model size. Both controls keep the same first dense layer and
2,048-wide, 16-head attention. Each later feed-forward path becomes one
SwiGLU with a hidden width of 11,280 for Active or 92,944 for Total. The
MoE uses two shared experts and six of the 64 routed experts per token,
all with a hidden width of 1,408. Each parameter count includes both
embedding matrices. The active count is a rough guide to matrix arithmetic.
Every expert still needs storage and an optimizer update.

## Two layers on an RTX 4090

The two-layer MoE has one sparse layer. Its full parameter count is
1,091,315,712 and its active count is 589,572,096. The corresponding
controls have 1,091,282,944 and 589,539,328 parameters. The wider
attention control from the character sweep would exceed this budget
even before adding any feed-forward weights.

| Model | Rate | Final loss | Steady tokens/s | Live GiB | Targets to 9.0 | Steady s to 9.0 | Wall s to 9.0 | Epoch wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active | 0.01 | 8.7915 | 50,960 | 2.21 | 245,760 | 4.75 | 11.45 | 12.61 |
| MoE | 0.01 | 8.7632 | 43,459 | 5.11 | 245,760 | 5.56 | 13.69 | 15.04 |
| Total | 0.01 | 8.8958 | 23,898 | 4.08 | 294,912 | 12.17 | 21.96 | 21.96 |
| Active | 0.02 | 8.4398 | 50,628 | 2.21 | 147,456 | 2.83 | 8.26 | 11.81 |
| MoE | 0.02 | 8.4175 | 43,219 | 5.11 | 147,456 | 3.32 | 10.94 | 15.02 |
| Total | 0.02 | 8.5512 | 23,854 | 4.08 | 196,608 | 8.07 | 16.89 | 22.01 |

At learning rate 0.02, the median MoE throughput was
81% higher than Total and 15% lower than Active. The MoE used
more live device memory than either dense model. Live GiB measures
allocations between updates and excludes temporary storage.

Each column reports the median over initializer seeds 42, 43 and 44.
The [curves](rtx4090_full.csv) include both learning rates per model.
Each time-to-loss measurement uses the first score at or below 9.0. The
validation interval is 49,152 targets, so crossings between evaluations
are unresolved. Wall seconds include token loading, initialization,
compilation, updates and validation. Steady seconds count only updates
after the first, excluding validation. Steady throughput covers the whole
epoch except the first update.

The host was shared. Our training jobs used a lock to take turns on
the measured GPU. All trials are included. The slowest MoE run at
learning rate 0.01 took 49.35 wall seconds. The other two took
14.82 and 15.04 seconds. Most of that difference occurred before
the second update, so the wall times are sensitive to setup and host load.

## Reproduce

Use the CUDA setup from the example and a Fox opam switch with the
dependencies installed. The measurements used Fox revision `b1866f0`,
CUDA PJRT 0.119 and cuDNN 9.29. The memory-fraction setting asks the
allocator for 90% of the visible GPU memory. On this host, the allocator
logged failed attempts to
reserve 21.17 and 19.05 GiB, then succeeded with a smaller request.
The training steps all completed.

```bash
set -eu
scratch=$(mktemp -d)
logs="$scratch/logs"
uv run example/deepseek_moe/data/prepare.py "$scratch/ids"
opam exec -- dune build example/deepseek_moe/full.exe
full=_build/default/example/deepseek_moe/full.exe
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
sweep () {
  local seed=$1 rate=$2
  shift 2
  for model in "$@"; do
    dir="$logs/$model-$rate"
    mkdir -p "$dir"
    args=(-dense "$model")
    if [[ $model == moe ]]; then args=(-cache-experts); fi
    opam exec -- "$full" -tokens "$scratch/ids" -layers 2 -time 4096 \
      -epoch -keep-activations -memory-fraction 0.90 -seed "$seed" \
      -learning-rate "$rate" "${args[@]}" > "$dir/$seed.log"
  done
}
sweep 42 0.01 active total moe
sweep 42 0.02 moe total active
sweep 43 0.02 active moe total
sweep 43 0.01 total moe active
sweep 44 0.01 moe active total
sweep 44 0.02 total active moe
```

Collect the logs or inspect the recorded runs with Python 3.10 or newer.

```bash
bench=benchmarks/deepseek_moe
python3 "$bench/epoch.py" collect "$logs" > "$scratch/results.csv"
python3 "$bench/epoch.py" report "$scratch/results.csv" --target 9
python3 "$bench/epoch.py" report "$bench/rtx4090_full.csv" --target 9
```
