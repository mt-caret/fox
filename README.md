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

<!-- TODO: add usage example -->

## Building

Fox targets [OxCaml](https://oxcaml.org/): it uses OxCaml's effect-handler
syntax and the modal Jane Street libraries, and builds against a local opam
switch on `ocaml-variants.5.4.0+ox` with a committed lockfile
(`fox.opam.locked`). It depends on a pinned
[`xla`](https://github.com/mt-caret/ocaml-xla), which binds a prebuilt XLA
extension blob, and on Jane Street's [`torch`](https://github.com/janestreet/torch)
for the PyTorch backend (`lib/torch`), which binds a prebuilt libtorch.

### One-time setup

Download the XLA extension (elixir-nx/xla v0.4.4) and libtorch (2.7.1, CPU),
and point `XLA_EXTENSION_DIR` and `LIBTORCH` at them. The C++ stubs need their
headers at build time; the runtime `rpath` is baked in, so no `LD_LIBRARY_PATH`
is needed once built:

```bash
wget https://github.com/elixir-nx/xla/releases/download/v0.4.4/xla_extension-x86_64-linux-gnu-cpu.tar.gz
tar -xzf xla_extension-x86_64-linux-gnu-cpu.tar.gz   # -> ./xla_extension
export XLA_EXTENSION_DIR=$PWD/xla_extension

wget "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip" -O libtorch.zip
unzip -q libtorch.zip   # -> ./libtorch
export LIBTORCH=$PWD/libtorch
```

(On platforms other than linux x86_64, download the matching archives instead.)

Create the switch from the lockfile:

```bash
opam switch create . 5.4.0+ox \
  --repos fox-overlay=$PWD/opam-overlay,ox-b55228f98b66=git+https://github.com/oxcaml/opam-repository.git#b55228f98b66180813286ab3b6719436efb29529,default \
  --locked
```

`opam-overlay/` comes first so that its `torch`, patched to build against a
CPU-only libtorch, takes precedence over the OxCaml repository's (see
[`lib/torch/README.md`](lib/torch/README.md)).

The OxCaml repository is pinned to a commit because the lockfile pins
`oxcaml {= "latest"}`, a version name that the repository repoints at each new
compiler release; against a newer commit the lockfile stops resolving. Keep
this commit in sync with `.github/workflows/build.yml`.

### Build and test

```bash
XLA_EXTENSION_DIR=$PWD/xla_extension dune build @default @runtest
```

### Regenerating the lockfile

After changing dependencies (or bumping the pinned OxCaml repository commit and
recreating the switch without `--locked`), refresh `fox.opam.locked`.
`ocamlformat` is installed explicitly so it lands in the lockfile for CI's
`@fmt` check; `--with-dev-setup` would also pull in `odoc` and `utop`, which the
OxCaml repository does not yet provide for 5.4.0+ox:

```bash
XLA_EXTENSION_DIR=$PWD/xla_extension LIBTORCH=$PWD/libtorch opam install . --deps-only --with-test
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