# FineWeb training with NorMuon

Both programs first crossed **3.28** after 3,250 updates
(1,703,936,000 training targets). Fox reached 3.277487 and PyTorch
3.277330. Fox used 2.9% less elapsed GPU time on this pair. Its
warm throughput was 1.7% higher.

| Trainer | First ≤3.28 | Final loss | Training GPU-h to target | Elapsed GPU-h to target | Warm targets/s |
|---|---:|---:|---:|---:|---:|
| PyTorch | 3,250 | 3.275600 | 0.6313 | 0.6688 | 771,793 |
| Fox | 3,250 | 3.275696 | 0.6067 | 0.6492 | 784,872 |

Each row is one full run on the **same B300**. Loss means mean validation
cross entropy in nats per target. We evaluated every 125 steps and again at
3,300. The first evaluation below the target brackets the crossing
within one interval. The
[CSV](curves.csv) includes every evaluation, including step zero.

The first training update took 13.24 seconds in Fox and 64.20 seconds
in PyTorch. Both first updates include compilation. This accounts for
50.96 of the 70.57 elapsed seconds saved at step 3,250. Later training
updates saved another 37.33 seconds. Time outside training, including
initialization and evaluation, was 17.72 seconds longer in Fox. These
figures describe intervals on the two clocks. They do not isolate
compiler time.

## Which baseline?

The [published log](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/results/20260503_normuon/e0d0185f-ccb8-426d-8265-a4e762ec69f6.txt)
contains both the NorMuon program and ten training runs. This is the
optimization track of modded-nanoGPT. Its architecture and training
budget differ from the unrestricted short track, karpathy/nanoGPT
and [the earlier Shakespeare benchmark](../README.md).

The ten published runs on eight H200s averaged 3.278794 at step 3,250.
Nine were at or below 3.28. At 3,300 all ten passed with a mean of
3.277076. Their average cost to the first recorded crossing was
1.043 H200 GPU-hours. Their clock excludes validation. The runs
reuse one process, so only the first pays full startup costs. Use
the single-device rerun above for comparing implementations.

## What matched?

* Same 18 [FineWeb files](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/889765ea1f903759787add96995d81171b632d0c)
  with GPT-2 tokenization. Both skip the tail of a training shard after
  190 updates. Every validation scores the same first 10,485,760 held-out
  targets.
* Same 3,300 updates. Each accumulates eight microbatches of 64 sequences
  of 1,024 targets. That gives 524,288 targets per update and 1,730,150,400
  targets in total.
* Twelve blocks, width 768, six attention heads, squared ReLU, RMS
  normalization, rotary embeddings, trainable biases, a separate
  50,304-way classifier and a smooth bound of 15 before cross entropy.
* Twelve Newton–Schulz iterations per NorMuon step. The nonmatrix
  parameters, token embeddings and classifier weights use AdamW. The
  learning rate decays linearly over the final 70% of updates.
* A new process and empty compiler caches per trainer. The reference
  uses `model.compile(dynamic=False)` and runs first. No profiler.

Fox uses Float32 master weights and optimizer state and accumulates
mean gradients. The reference uses a Bfloat16 embedding and sums
gradients. Fox uses a Bfloat16 online loss during training. Both score
the bounded logits in Float32 during validation. The programs use
different random generators and reduction orders. Fox uses seed
1,337. The reference does not set a seed. The experiment measures
a complete recipe. It cannot isolate the effect of a single kernel
or establish a distribution of runtimes.

## Clocks

The training clock includes input preparation, updates and compilation
charged during training. It pauses for evaluation. The elapsed clock
starts immediately before launching the reference Python worker group,
or on entry to the Fox training command, and includes initialization
and evaluation through the recorded loss. Neither clock includes
building Fox, installing dependencies, renting a machine or downloading
the dataset. GPU-hours are seconds times the device count divided by
3,600. Warm throughput uses training time between the evaluations at
steps 125 and 3,300. This drops initial compilation for both systems.

## Reproduce

The machine had one B300 SXM6 AC with a 1,100 W power limit, driver
595.112.13 and a Xeon 6767P. Both programs used the same 16 CPU cores.
The reference ran in Python 3.12 with PyTorch 2.16.0+cu132 and Triton
3.9.0. Fox used the release build of [8840325](https://github.com/mt-caret/fox/commit/8840325),
the pinned OCaml OpenXLA adapter and the CUDA 12.9.1 environment with
cuDNN 9.29.0. Set `ox` and `cuda_work` as in the
[CUDA setup](../../../README.md#device-values-and-cuda). Run these
commands in Bash from the repository root. Use a new working directory.

```bash
set -euo pipefail
run=$(mktemp -d)
report="$PWD/benchmarks/nanogpt/normuon"
cores=28,32,34,36,38,40,42,44,52,54,60,62,64,70,72,74  # Adjust for your machine.
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$run/cache" OCAMLRUNPARAM=b,s=1M
unset NVIDIA_TF32_OVERRIDE
mkdir -p "$run/data"
ln -s "$XDG_CACHE_HOME/fox" "$run/data/fineweb10B"

rev=4ea6b937337a4889b8cfe3f38a93d120048d8f71
log=e0d0185f-ccb8-426d-8265-a4e762ec69f6.txt
url=https://raw.githubusercontent.com/KellerJordan/modded-nanogpt
curl -fsSL "$url/$rev/records/track_3_optimization/results/20260503_normuon/$log" -o "$run/published.txt"
echo "9e2f00546c93f20af7df2ebe5bc39d6a231fcf3f61f78ecd0ca6da2392fc77c1  $run/published.txt" | sha256sum -c -
head -n 423 "$run/published.txt" > "$run/normuon.py"

opam exec -- dune build --profile release example/gpt/speedrun/train.exe
fox=(taskset -c "$cores" "$ox/tools/with-cuda" "$cuda_work" opam exec --
     _build/default/example/gpt/speedrun/train.exe -cuda -devices 1
     -shards 18 -seed 1337 -optimizer normuon12 -record-rates -bias
     -validation-f32 -shard-local -schedule-steps 3300)
flags="--xla_gpu_enable_triton_gemm=false --xla_gpu_shard_autotuning=false"

# Download and verify the shards before either measured run.
CUDA_CACHE_PATH="$run/prepare" XLA_FLAGS="$flags" "${fox[@]}" \
  -batch 1 -accumulation 1 -steps 1 -gap 1 -validation 1
(
  cd "$run"
  taskset -c "$cores" python "$report/reference.py" normuon.py | tee torch.log
)
CUDA_CACHE_PATH="$run/driver" XLA_FLAGS="$flags" "${fox[@]}" \
  -batch 64 -accumulation 8 -steps 3300 -gap 125 -validation 160 | tee "$run/fox.log"

python "$report/curves.py" --published "$run/published.txt" \
  --torch "$run/torch.log" --fox fox "$run/fox.log" > "$run/curves.csv"
```
