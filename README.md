# Fox - Functional OCaml + XLA

Fox is an OCaml library for automatic differentiation and numerical computing,
inspired heavily by Jax. It provides a flexible framework for automatically
differentiating and XLA-jit-compiling tensor-based computations.

Please note that this library is still under active development and lacks
many features.

## Available features

- **Automatic Differentiation**: Support for forward-mode and reverse-mode automatic differentiation
- **Higher-Order Derivatives**: Compute nth-order derivatives of functions
- **JIT Compilation**: Just-in-time compilation to XLA
- **Tree-based Value Representation**: Efficient handling of complex data structures through tree-based representations

### Batched attention

For an input shaped `[batch; tokens; features]`, this example gathers three
keys per batch and returns one context vector per token. The repeated key
receives both contributions when computing the gradient.

```ocaml
open! Core
open! Fox_core

let attention x =
  let keys = Value.gather x ~dim:1 ~indices:[: 2; 0; 2 :] in
  let scores = Value.matmul x (Value.transpose keys) in
  Value.matmul (Value.softmax scores ~dim:(-1)) keys
;;

let gradient x = grad' ~x ~f:(fun x -> Value.sum (attention x))
let run = Staged.unstage (Fox_jit.jit' ~f:gradient ())
```

Gather indices are static, zero-based OCaml integers. `Value.transpose`
swaps the last two axes. Use `Value.permute ~axes` for other permutations.

## Building

Fox uses [OxCaml](https://oxcaml.org/) 5.4.0+ox on Linux x86-64. Its JIT uses
[ocaml-openxla](https://github.com/mt-caret/ocaml-openxla). The
[opam overlay](opam-overlay) supplies the pinned OCaml bindings and a
[Torch package](lib/torch/README.md) patched for CPU libtorch 2.7.1.

### One-time setup

Install libtorch before creating the local switch. Torch needs its headers
at build time and records the library path for later use.

```bash
wget "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip" -O libtorch.zip
unzip -q libtorch.zip   # -> ./libtorch
export LIBTORCH=$PWD/libtorch

opam switch create . 5.4.0+ox \
  --repos fox-overlay=$PWD/opam-overlay,ox-b55228f98b66=git+https://github.com/oxcaml/opam-repository.git#b55228f98b66180813286ab3b6719436efb29529,default \
  --deps-only --locked
```

In an existing Fox switch, run `opam update fox-overlay` followed by
`opam install . --deps-only --with-test --locked`.

Build the CPU runtime once per OpenXLA revision. This step uses Git, Python
3.9+, curl and Bazel to build from the same source pin as the bindings.
It downloads the pinned Bazel tool and build dependencies and needs tens of
GB of temporary disk space. Adjust the job count for your machine.

```bash
tools/build-openxla --jobs 4
```

If you already built the [pinned revision](https://github.com/mt-caret/ocaml-openxla/tree/824b8d382ad08a3c83697a8cf53f0049dd518e67)
with Dune, skip this step and set `OPENXLA_LIBRARY` to that build's
`libopenxla.so`. The loader checks that the adapter ABI matches the bindings.

### Build and test

```bash
export OPENXLA_LIBRARY="${OPENXLA_LIBRARY:-$PWD/_openxla/libopenxla.so}"
opam exec -- dune build @default @runtest @fmt
```

### Optional CUDA execution

`Fox_jit.jit` and `Fox_jit.jit'` default to a shared CPU client. Pass
`~client:(Openxla.Client.gpu ())` to compile and run on an NVIDIA GPU.
JIT inputs are floats. Constants and results can also be boolean.
Each invocation releases its temporary device buffers as the results are
copied back to the host. For compatible elementwise updates, the JIT lets
OpenXLA reuse a temporary input allocation for the result. Host tensors
remain usable. Compiled executables stay cached across calls.

Follow the [CUDA build guide](https://github.com/mt-caret/ocaml-openxla/blob/824b8d382ad08a3c83697a8cf53f0049dd518e67/docs/building.md#cuda)
at the pinned revision. With the toolkit on the runtime search paths,
set `OPENXLA_GPU_PLUGIN` to the resulting `pjrt_c_api_gpu_plugin.so` and run
`opam exec -- dune build @runtest-gpu --force`.

### Regenerating the lockfile

Keep the OxCaml repository revision in sync with `.github/workflows/build.yml`.
The lockfile pins `oxcaml {= "latest"}`, which changes with each compiler release.

After changing dependencies (or bumping the pinned OxCaml repository commit and
recreating the switch without `--locked`), refresh `fox.opam.locked`.
`ocamlformat` is installed explicitly so it lands in the lockfile for CI's
`@fmt` check; `--with-dev-setup` would also pull in `odoc` and `utop`, which the
OxCaml repository does not yet provide for 5.4.0+ox:

```bash
LIBTORCH=$PWD/libtorch opam install . --deps-only --with-test
opam install ocamlformat
opam lock .
```

## TODO

- [x] Support non-singleton tensors in vjp
- [x] Better shape and type story
- [x] Basic tensor operations for simple neural network example
  - [x] 2d matmuls
  - [x] sum
  - [x] random other things
- [x] Print XLA HLO module
- [ ] Add JIT caching story
- [ ] Pytorch backend
- [x] Testing framework for diffing op backends (XLA, Pytorch, OCaml)
  - [x] Quickcheck generators
  - [x] Diff XLA backend and OCaml
  - [ ] Diff OCaml/XLA vjp and Pytorch
- [ ] Support various types (ints, bools, etc.)
- [ ] Shape inference?
- [ ] Mixed-precision support
- [ ] Custom operator support
