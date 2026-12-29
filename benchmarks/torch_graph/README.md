# Running a Fox gradient through Inductor

The example traces a Float32 loss with Fox, differentiates it in Fox
and exports both results. Python builds a Torch FX graph, checks
`torch.compile(..., fullgraph=True)` against PyTorch autograd, then
exports the graph and runs AOTInductor. Two separate OCaml programs
load the resulting CUDA shared object and read the returned tensors.
The inference processes require libtorch and the generated files.
They do not start Python.

The two bindings provide overlapping native symbols, so the example
links the ordinary and reference-counted versions separately. Both
load the model once and run it on two inputs. The second program
releases each call's returned tensors at the end of its RC scope.

## Run

Use the [CUDA Torch overlay](../../lib/torch/README.md#cuda), including
its new `Aoti_runner.run`, and the same PyTorch 2.7.1+cu126 wheel for
compilation and execution. The script below uses its CUDA headers. With
a system CUDA toolkit, set `CUDA_HOME` to the toolkit root instead.
The driver, GPU architecture and libtorch version must be compatible.
Keep the generated shared object and kernels together.

From the repository root run the following in the configured environment.

```sh
set -eu
nv=$(dirname "$LIBTORCH")/nvidia
export CUDA_HOME=$(mktemp -d)
mkdir -p "$CUDA_HOME"/lib64 "$CUDA_HOME"/bin "$CUDA_HOME"/include
ln -s "$nv/cuda_runtime/lib/libcudart.so.12" "$CUDA_HOME/lib64/libcudart.so"
export LIBRARY_PATH="$CUDA_HOME/lib64:$LIBTORCH/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=0
export FOX_AOTI=true
src=benchmarks/torch_graph
bin=_build/default/$src
opam exec -- dune build "$src/export.exe" "$src/run.exe" "$src/run_rc.exe"
model=$("$bin/export.exe" | .venv-torch/bin/python "$src/compile.py")
for runner in run run_rc
do
  "$bin/$runner.exe" "$model" | diff -u "$src/expected.txt" -
done
```

## Scope

This is a proof of concept for a fixed contiguous 2×2 Float32 input on
CUDA, with a scalar loss and a matrix gradient. The exporter handles just
the operations in this graph. It rejects other operations. A production
backend needs a typed input and output contract, validation of devices,
strides, shapes and types, a compilation cache, and more lowering rules.
Only load artifacts compiled from trusted code. The compiler uses the
version-specific `torch._inductor.aot_compile` entry point because the
OCaml loader takes an individual shared object. The newer packaged model
format needs a different loader.
