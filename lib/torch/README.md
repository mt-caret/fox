# Fox and libtorch

`Fox_torch.Pytorch.handle ~f` evaluates individual Fox operations with
libtorch and returns host tensors. It is used for differential testing.

`handle_on_device` executes operations on an explicit Torch device. The
following example keeps the weight and all intermediate results on CUDA.

```ocaml
open! Core
open! Fox_core
module Pytorch = Fox_torch.Pytorch

let%fox project
  ~(weight : (Value.t[@shape [ input; output ]]))
  (x : (Value.t[@shape [ batch; input ]]))
  : (Value.t[@shape [ batch; output ]])
  =
  Value.matmul x weight
;;

let device = Torch.Device.Cuda 0
let weight = Pytorch.device_put ~device weight
let y = Pytorch.handle_on_device ~device ~f:(fun () -> (project [@fox]) ~weight x)
let host = Value.to_tensor_exn y
```

Host arguments are uploaded when consumed. Reuse `device_put` results to
avoid repeated uploads. A value from another backend or device raises.
Reading a result with `Value.to_tensor_exn` creates a host copy. Index
validation also reads indices on the host. This path dispatches each
operation eagerly, including the primitives that Fox emits during
automatic differentiation.

Fox Float, Float32, Bfloat16 and Int64 correspond to Torch Double, Float,
BFloat16 and Int64. Fox booleans convert through bytes. The handler
normalizes Torch Bool outputs when copying back to Fox.

## CUDA

Use the [Fox switch setup](../../README.md#building), including the local
opam overlay. Jane Street's generated ATen bindings require libtorch 2.7.x.
The overlay detects `libtorch_cuda.so` at build time. The following uses
a matching Linux x86-64 PyTorch wheel and CUDA headers. Keep this directory
in place because Dune records the libtorch library path.

```sh
uv venv --python 3.12 .venv-torch
uv pip install --python .venv-torch/bin/python torch==2.7.1 nvidia-cuda-nvcc-cu12==12.6.85
export LIBTORCH=$(.venv-torch/bin/python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
nv=$(dirname "$LIBTORCH")/nvidia
export CPLUS_INCLUDE_PATH="$nv/cuda_runtime/include:$nv/cuda_nvcc/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
opam update fox-overlay
opam install --locked --deps-only --with-test . ./openxla
opam exec -- dune build @runtest-torch-gpu
```

When switching an existing configuration between CPU and CUDA, rebuild
the binding with `opam reinstall torch` after exporting the new paths.
The [standalone test](../../test/torch_cuda/smoke.ml) verifies device
placement, forward evaluation and gradients against Fox.

## CPU

Follow the [CPU installation](../../README.md#optional-torch-backend-and-test-suite).
The same overlay builds against CPU libtorch 2.7.1 on Linux x86-64 and macOS arm64
without a CUDA toolkit. GPU-only AOTInductor calls raise on that build.

## Binding patches

The [overlay](../../opam-overlay/packages/torch) verifies the pinned
upstream source and both patches. `torch-libtorch.patch` makes CUDA
conditional and propagates link flags to executables. `torch-aoti.patch`
adds `Aoti_runner.run` to the GC-managed and reference-counted bindings.
It accepts a precompiled CUDA model and returns its ordered tensor
outputs. Callers must supply the input count, types, shapes, strides and
devices the exported model expects. Use `run_unit` for side effects only.

See [the AOTInductor example](../../benchmarks/torch_graph/README.md) for
a small end-to-end comparison of the two runners. Set `FOX_AOTI=true` to
build the example after installing the patched binding.
