# Fox

Fox is an experimental OCaml library for tensor operations, forward and reverse
automatic differentiation, and JIT compilation with OpenXLA. Programs can run
eagerly, through Torch, or compiled for CPU or CUDA.

## Batched attention

For an input of shape `[batch; tokens; features]`, gather a subset of keys
and differentiate the sum of the context vectors. Repeated keys receive
all their gradient contributions.

```ocaml
open! Core
open! Fox_core

let attention ~indices x =
  let keys = Value.gather x ~dim:1 ~indices in
  let scores = Value.matmul x (Value.transpose keys) in
  Value.matmul (Value.softmax scores ~dim:(-1)) keys
;;

let gradient (x, indices) =
  grad' ~x ~f:(fun x -> Value.sum (attention ~indices x))
;;

let run =
  Staged.unstage
    (Fox_jit.jit (module Value.Tuple2) (module Value) ~f:gradient ())
;;

let x =
  Tensor.normal ~dims:[: 2; 4; 8 :] ~rng:(Splittable_random.of_int 42) ()
  |> Value.of_tensor
;;

let dx = run (x, Value.indices [: 2; 0; 2 :])
```

`Value.indices` creates an Int64 vector. An index tensor of any rank replaces
the selected axis with its own dimensions. For example, gathering rows of an
embedding table with `[batch; time]` token IDs produces `[batch; time; width]`.
Changing only the IDs reuses the compiled program. Invalid indices raise
by default. The underlying gather and scatter-add both clamp to the
nearest endpoint, so the operations remain transposes.

Fox supports `Float` (float64), `Float32`, `Bool` and `Int64`. Only floating-point
values have tangents. Typed `Float32` tensors use OxCaml's native `float32` scalars.
For example, `Tensor.of_list Float32 [ 1.0s; 2.0s ]` builds a vector and
`Value.of_float32 1.0s` builds a scalar. Use `Value.scalar_like x 1.` to match
the precision of `x`. Mixing precisions raises an error.

## Examples

After [building](#building), run any of these small, deterministic examples
without downloading data or weights.

```bash
opam exec -- dune exec example/fox_examples.exe -- nanogpt
opam exec -- dune exec example/fox_examples.exe -- whisper
opam exec -- dune exec example/fox_examples.exe -- vit
opam exec -- dune exec example/fox_examples.exe -- gcn
opam exec -- dune exec example/fox_examples.exe -- mnist -check
```

The [models](example/models) demonstrate a tied-embedding language model,
an encoder and decoder for synthetic log-mel features, a vision transformer
and a graph convolutional network. Each checks its logits against a PyTorch
reference, compares input gradients across backends and checks a directional
derivative by finite differences. The [MNIST example](example/mnist.ml)
compares three compiled training steps with host updates. Omit `-check` to
train on the four uncompressed IDX files in `mnist/`. Append `-cuda` to any
command to run its compiled computation on the GPU.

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

If you already built the [pinned revision](https://github.com/mt-caret/ocaml-openxla/tree/c151ec520a41f3d5cacd4379d0b0e8c7be9029b6)
with Dune, skip this step and set `OPENXLA_LIBRARY` to that build's
`libopenxla.so`. The loader checks that the adapter ABI matches the bindings.

### Build and test

```bash
export OPENXLA_LIBRARY="${OPENXLA_LIBRARY:-$PWD/_openxla/libopenxla.so}"
opam exec -- dune build @default @runtest @fmt
```

### Device values and CUDA

`Fox_jit.jit` and `Fox_jit.jit'` default to a shared CPU client. Pass
`~client:(Openxla.Client.gpu ())` to compile and run on an NVIDIA GPU.

JIT results stay on the device by default, including on CPU. Pass them directly
to another JIT call on the same client. Printing, `Value.to_tensor_exn` and
ordinary eager operations copy data back on demand. Fox runs eager operations
on the host even when the JIT targets CUDA. Use ``~result:`Host`` to request host
results directly. To track copies, create a counter with `Fox_jit.Transfers.create ()`
and pass it as `~transfers`.

The GC reclaims dropped buffers automatically. On backends with allocator
statistics, Fox also requests a collection when live bytes grow by 128 MiB
above the last measured live set. Use `Fox_jit.release` for immediate cleanup
or opt into donation to let OpenXLA reuse an input allocation.

```ocaml
let step =
  Staged.unstage
    (Fox_jit.jit' ~donate:List.return ~f:(fun x -> Value.neg x) ())
;;

let next = step dx
let () = Fox_jit.release next
```

Donation consumes the chosen device values, including any OCaml aliases.
Reading `dx` after this step raises, even if a device-side check fails.
Host inputs remain usable. To upload weights once before training, use
`Fox_jit.device_put`.

Follow the [CUDA build guide](https://github.com/mt-caret/ocaml-openxla/blob/c151ec520a41f3d5cacd4379d0b0e8c7be9029b6/docs/building.md#cuda)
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
