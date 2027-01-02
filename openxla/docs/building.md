# Building ocaml-openxla

## OCaml toolchain

Run binding commands from the `openxla/` directory unless a section
specifies the Fox root. To work on [Fox and the bindings](../../README.md#building)
together, share the switch at the Fox root. Dune puts the shared build products
under `_build/default/openxla/` there. To work on just the bindings, use
`dune build --root .` from `openxla/` for a separate build directory.

The tested switch uses OxCaml 5.4.0+ox and Dune 3.25.0. From the project
root, create a local switch using the checked-in opam locks and
the same OxCaml repository snapshot as Fox.

```sh
opam switch create . 5.4.0+ox --deps-only --locked --with-test \
  --repos ox-b55228f98b66=git+https://github.com/oxcaml/opam-repository.git#b55228f98b66180813286ab3b6719436efb29529,default
eval "$(opam env)"
```

The snapshot matters because the `oxcaml` metapackage uses the version name
`latest`. In a compatible existing switch, run
`opam install --deps-only --locked --with-test .`. To update the lock intentionally, run
`dune build openxla.opam openxla_run.opam openxla_async.opam` followed by
`opam lock ./openxla.opam ./openxla_run.opam ./openxla_async.opam` in a
switch that has this checkout's `openxla.dev` installed.
Use `opam install ./openxla.opam --locked` to install only the bindings, or
[`openxla_run`](distributed.md) to install just the worker launcher.
[Async support](async.md) has its own package and lock.

## Linux CPU CI

The [Fox workflow](../../.github/workflows/build.yml) uses Ubuntu 24.04,
the pinned XLA toolchain and an explicit x86-64-v3 baseline. The regular
Dune build remains offline. The manifest records a `native_inputs`
digest of the native sources, XLA gitlink, root `.gitmodules`, patches,
flags, build scripts, platform and recipe. The cache key also includes
the exact runner image version. A binding-only change can reuse a matching
build in [GitHub's cache scope](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching#restrictions-for-accessing-a-cache).
On a cache hit we verify the bytes and record both the original build
revision and the current binding revision.

On a cache miss, CI tries the [pinned CPU release](#pin-a-cpu-release-in-fox)
before starting Bazel. A new runner image can use that release if the
native inputs match and the host supports it. CI keeps the original
manifest bytes, including the earlier revision and runner image, in
`release-manifest.json`. It never saves a download to the source cache.
A missing or stale pin, a change to native inputs or an unsupported host
triggers a source build. Download or verification errors fail the job.
An interrupted build can resume from a separate cache of completed Bazel
actions.

A clean second job checks the manifest digest and the library. For a
release, it independently checks the committed pin, ELF metadata and
ABI without downloading anything. Both paths run the CPU binding,
bytecode, loader and ownership tests. They also run vector addition and
matrix multiplication on an emulated Haswell CPU without TSX to exercise
the adapter and a JIT computation with the baseline ISA.

To repeat the test stage locally, use a trusted `openxla-cpu` CI
artifact for the exact checkout. Extract it into an empty
`openxla/ci-inputs/` and check the manifest digest against the producing
run. From the Fox root, verify the package according to its receipt. For a
source build, set `image` to the runner image version from that run.

```sh
set -e
if test -f openxla/ci-inputs/release-manifest.json; then
  python3 tools/openxla_cpu.py check-release
else
  python3 openxla/tools/cpu_ci.py check --image "$image"
fi
OPENXLA_CI_INPUTS=1 dune build @openxla/test/runtest
```

Setting `OPENXLA_CI_INPUTS=1` selects `openxla/ci-inputs/libopenxla.so` as a
Dune dependency while keeping the development profile and its warnings.
Dune does not download or authenticate that file. Use the normal
source build for untrusted or unsupported packages.

## Publish a tested CPU package

A maintainer can turn a successful CPU run on `main` into an
[immutable prerelease](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases).
The workflow has read-only permissions. Use a clean, trusted checkout
of the exact commit that ran. The following command downloads the
artifact to a temporary directory, verifies it, and prints the proposed
tag and SHA-256 digests. It does not create a release.

```sh
python3 openxla/tools/publish_cpu.py "$run_id"
```

Only a push to `main` or a manual dispatch on `main` qualifies. The
`openxla` and `build` jobs must have passed. The publisher rejects a
run that reused a pinned release. To get a publishable package, dispatch
`build.yml` on `main` with `source=true`. This still permits a verified hit
in the image-specific source cache. Use a fresh run if the artifact has
expired. The tag includes the recipe, CPU baseline, ABI and full Fox commit.
The manifest also records the minimum glibc version and build commit.

Publishing is irreversible. It requires the repository owner to enable
immutable releases, and an authenticated GitHub CLI with access to read
the repository setting and the workflow artifacts and write releases.
To publish the checked run, use the same command with `--publish`.

The publisher requires a single unexpired CPU artifact for the run,
downloads it by ID and refuses an existing draft for the same tag.
It creates a new draft, uploads `libopenxla.so` and
`manifest.json`, and checks the uploaded digests and sizes before
publishing. It refuses an existing tag. If it stops after creating a
draft, inspect the draft and the error before retrying. Pin the printed
manifest digest in the consumer only after the final check confirms
that the release is immutable and the tag targets the requested commit.
CUDA plugins are built separately.

## Pin a CPU release in Fox

On Linux x86-64 with a C compiler, run the following from the Fox root.
Omit `--revision` to use `HEAD`. An older release must be an ancestor with
the same native input digest. The pin command checks GitHub's immutable
release metadata, tag target and asset digests before writing
`openxla/cpu-release.json`. Review and commit this file.

```sh
python3 tools/openxla_cpu.py pin --revision "$published_commit"
python3 tools/openxla_cpu.py fetch
```

Fetching checks the pinned manifest, XLA gitlink, library digest, host
capabilities and ABI before replacing `openxla/ci-inputs/libopenxla.so`.
A shallow checkout is sufficient for this step. An absent or stale pin,
local native edits or an unsupported host produce exit code 3, allowing
a source build. Verification failures stop the download with an error.

## Native build

On macOS arm64, build the CPU adapter online from the Fox root with
`tools/build-openxla` (using Xcode, Git, Python 3.9+, curl and `patch`), then set
`OPENXLA_CI_INPUTS=1` and `OPENXLA_LIBRARY="$PWD/openxla/ci-inputs/libopenxla.so"`.

For the offline Bubblewrap Dune build below, use Linux x86-64, Git, Python 3.9+,
tar, curl, GNU patch, a C compiler and Bubblewrap.
The checkout, Dune build directory and optional Bazel cache must be outside
`/tmp`. Bubblewrap must be allowed to create a network namespace.

```sh
python3 tools/prepare.py
export OPENXLA_BAZEL_CACHE="$HOME/.cache/ocaml-openxla/bazel"  # optional
dune build
dune runtest
dune exec examples/vector_add.exe
```

Preparation is the only step here that needs network access. It initializes
the [OpenXLA submodule](../vendor/openxla) if needed. The submodule pins XLA
and specifies the Bazel version in `.bazelversion`. Preparation reuses an
installed `bazel` if it matches [the pinned checksum](../native/pins.json),
otherwise it downloads the corresponding Linux executable.

Bazel resolves and patches XLA's [dependencies](dependencies.md) in a
separate workspace. Preparation saves its vendor tree and generated module
lockfile in `prepared/bundle.tar` and copies Bazel to `prepared/bazel`.
The submodule remains a direct Dune dependency. Keep the preparation
workspace for retries, or set `--work-dir` to a dedicated path outside the
checkout. The default is `~/.cache/ocaml-openxla/<xla-commit>/cpu`.

The adapter build applies a [coordinator patch](../native/coordinator.patch)
in its private copy of XLA. It prevents independent jobs sharing a port
and reports a failed gRPC bind as an error to the calling process.

Allow space for the workspace, the roughly 16 GB CPU bundle, sandbox
copies, compiler outputs, and any optional cache. The native action uses
fresh Bazel state and disables downloads. Bubblewrap blocks networking and
hides the host's `/tmp` during compilation. Host utilities and the kernel
remain inputs. Only use bundles you trust.

`dune runtest` includes [ownership and borrowing checks](../test/ownership.mlt)
using `ocaml-expect` from the test-only dependency `toplevel_expect_test`.
`dune build @check-driver` runs the Python tests for preparing Bazel inputs.
`dune build @native`
builds just the shared backend. Unchanged native inputs skip the build.
The optional Bazel disk cache reuses compiled objects across rebuilds.
Bazel uses up to 100 jobs as set in [build-flags.json](../native/build-flags.json),
independently of Dune's `-j`.

After changing the submodule revision, run `git submodule update --init`
and prepare again. Rerun preparation after changing pins, Bazel flags, or
`native/BUILD.bazel`. Use a fresh work directory when changing pins.
C++ adapter edits only require a rebuild.

## CUDA

The default build includes a CPU client and a loader for CUDA PJRT plugins.
For the optional source-built NVIDIA plugin, prepare the CPU dependencies
above, then use a separate CUDA workspace. The plugin is built from the
same OpenXLA revision. It needs GNU patch and about 25 GB for its bundle.
Bazel uses a [cuDNN redistribution patch](../native/cudnn-redist.patch)
during preparation and compilation. The offline CUDA build also applies the
[packed attention patch](../native/packed-attention.patch) to its private
XLA copy. This adds packed attention with an optional device seed and offset
for dropout. Use `Op.Cudnn_attention.forward ~window:384 qkv` to restrict
each query to its own position and the previous 383 keys. The backward pass
uses the same window. Omit `~window` for full causal attention.

The [NVFP4 store patch](../native/nvfp4-store.patch) lets cuDNN write a
BF16 result directly on SM 10.3 when a conversion to BF16 is the only
consumer of an NVFP4 matrix product. Accumulation and multiplication by
the global scale stay in F32. A product with an F32 consumer keeps its
original output type. Both CUDA patches leave the CPU build and the Git
submodule unchanged.

```sh
cuda_work="$HOME/.cache/ocaml-openxla/cuda-work"
python3 tools/prepare.py --cuda --work-dir "$cuda_work"
dune build --profile cuda @install
tools/with-cuda "$cuda_work" dune build --profile cuda @runtest-gpu --force
```

The CUDA profile installs the plugin next to `libopenxla.so`. To build just
the plugin, use `dune build --profile cuda @cuda`. The
[CUDA flags](../native/cuda-flags.json) select Clang, CUDA 12.9.1, cuDNN 9.29,
and targets `sm_80,compute_89`. Multi-GPU collectives use NCCL 2.30.7.
If you prepared an older CUDA bundle with NCCL disabled, rerun CUDA
preparation and rebuild the plugin.

Use `tools/with-cuda "$cuda_work" COMMAND [ARGS...]` to run with the NVIDIA
libraries (including NCCL), `ptxas` and libdevice from preparation. The
host supplies the NVIDIA driver. You can omit the helper when a compatible
toolkit is already on the runtime search paths.

```ocaml
let client = Openxla.Client.gpu ~device:0 ~memory_fraction:0.1 ()
let () = print_endline (Openxla.Client.device_kind client)
```

Device ordinals follow `CUDA_VISIBLE_DEVICES`. Allocation grows on demand
unless `~preallocate:true` is set. The default memory fraction is 0.75.
GPU initialization errors raise `Openxla.Error`. Use an explicit client
per backend and reuse it across compilations.

To use an existing compatible CUDA PJRT plugin, pass its absolute path with
`~plugin` or set `OPENXLA_GPU_PLUGIN`. In that case only the default CPU build
is needed. Set the plugin path before the first GPU client is created.

### Local replicas

`Client.gpus ~devices:[: 0; 1 :] ()` opens two visible GPUs. Pass strictly
increasing CUDA ordinals. Place each row of inputs on its corresponding
local device with `Buffer.of_bigarray ~device`. The zero-based device index
is the position in `devices`. Compile once with `Executable.compile_replicated`
and submit all local rows together to `Executable.run_replicated` or its
donating variants. Each replica must reach the same collectives in the
same order.

The [replica tests](../test/replicas.ml) normally use two virtual CPUs.
To run them on two GPUs with the plugin built above, use

```sh
OPENXLA_TEST_REPLICAS_GPU=1 \
OPENXLA_GPU_PLUGIN="$PWD/../_build/default/openxla/native/pjrt_c_api_gpu_plugin.so" \
  tools/with-cuda "$cuda_work" dune runtest --profile cuda --force
```

For a worker per GPU or a cluster of workers, follow the
[distributed CUDA guide](distributed.md). Preparing the CPU adapter again
pulls in the XLA coordination service and gRPC dependencies.

### Fused causal attention

`Op.Cudnn_attention.forward` reads BF16 or F16 queries, keys and values from
a single projection in `[batch, time, 3, heads, depth]` order. Its pullback
writes the gradient directly into the same layout. The forward pass can
use a single time step. Use unfused attention to differentiate a single
time step, since cuDNN requires at least two for the backward pass.

Compile with the matching CUDA plugin and a supported cuDNN attention
engine. The plugin requires cuDNN 9.29 or later in the 9.x series. Rerun
CUDA preparation and rebuild the plugin after changing the pin. When
upgrading from the CPU adapter that predates packed attention, also
prepare and rebuild that adapter.

The pinned Bazel toolchain lists cuDNN versions through 9.22. The
redistribution patch adds the digest of [NVIDIA’s 9.29 redistribution manifest](https://developer.download.nvidia.com/compute/cudnn/redist/redistrib_9.29.0.json).
Bazel verifies the archive against the manifest during preparation. The
Dune build consumes the prepared files offline.

If compilation reports an unregistered `__cudnn$fmhaPackedSoftmax` call,
point `OPENXLA_GPU_PLUGIN` at the plugin built from this revision.
Older plugins can also report `No serialized cuDNN graph` when several
layers share an attention shape under `--xla_gpu_deterministic_ops=true`.
Rebuild the CUDA plugin to update its graph cache handling.

The pinned cuDNN frontend rejects deterministic backward attention with
dropout on SM10 GPUs such as the B300. The GPU test suite checks dropout
under the default settings and repeats the dense tests with determinism
enabled. On GPUs that support deterministic dropout, run both with
`XLA_FLAGS=--xla_gpu_deterministic_ops=true` in the environment.

For dense packed causal attention without dropout, the CUDA plugin skips
XLA's preliminary output clears on cuDNN 9.29 and later 9.x releases. Every
query has a key, and the graph writes all output rows. NVIDIA's
[training example](https://github.com/NVIDIA/cudnn-frontend/blob/v1.26.0/benchmark/sdpa_benchmark_training/benchmark_single_sdpa.py#L1417-L1421)
uses uninitialized output buffers. cuDNN still [initializes its own query
gradient accumulator](https://github.com/NVIDIA/cudnn-frontend/blob/v1.26.0/include/cudnn_frontend/node/scaled_dot_product_flash_attention.h#L2128-L2136)
when the selected algorithm needs one.

For dropout, pass a scalar S64 seed per layer and training step. This lets
the pullback and checkpoint replay recover the original mask. A different
device or cuDNN kernel can change the samples and probability resolution.
At a requested rate of 0.2 on a B300, cuDNN 9.22 dropped about 3/16
of the visible entries, while 9.29 dropped about 51/256. Both scaled
surviving weights by 1/0.8. On an RTX 4090 the observed rate was near
0.2, but the kernel shared mask decisions across groups of query rows.
Use explicit attention when independent per-entry samples are required.

## Installation

To install only the OCaml library and its C stubs in an OxCaml switch,
follow the [opam instructions](opam-release.md#try-an-installation).
For a complete installation including the native runtime, use Dune.

```sh
dune build @install
dune install --prefix /path/to/prefix
```

For a GPU installation add `--profile cuda` to both commands.
Use the same OCaml compiler for consumers. The native libraries go in
`lib/stublibs`. The loader searches beside the stub DLL, in the active opam
switch, through `CAML_LD_LIBRARY_PATH`, and relative to the executable.
For a custom layout, set `OPENXLA_LIBRARY=/path/to/libopenxla.so` or call
`Openxla.Backend.load` before the first native operation. The backend and
plugin stay loaded until process exit.

Build the OCaml library and the native adapter from the same revision.
After an ABI change, rebuild both and restart any processes that loaded the
old library. The loader checks the adapter's ABI version and function table
size before making any calls. A mismatch raises `Openxla.Error` at load time.
If you set `OPENXLA_LIBRARY`, check that it points to the rebuilt adapter.

See the [opam release plan](opam-release.md) for packaging.

## Buffer lifetimes

Use [`Buffer.with_scope`](../examples/vector_add.ml) for a batch of
temporary buffers. The scope owns handles created with `of_bigarray_in`,
`of_bf16_bits_in`, `retain_in` and `Executable.run_in`. It releases them on
return or exception. The callback borrows those handles. OxCaml prevents
them from escaping the callback or being released by the borrower.

For a single buffer, `Buffer.with_release` takes ownership and lends the
handle to its callback. It also releases the handle if the callback raises.

```ocaml
let inspect client host =
  Buffer.with_release (Buffer.of_bigarray client host) Buffer.shape
```

For manual control, uploads and `Buffer.retain` return unique handles.
Use `borrow_` for temporary access when you plan to release the handle
later. A plain alias can forfeit uniqueness. Retaining makes another owner
of the same device storage without copying tensor data.

```ocaml
let inspect_and_release (b @ unique) =
  let shape = Buffer.shape (borrow_ b) in
  Buffer.release b;
  shape
```

OxCaml rejects double release, use after release and release during a
borrow. It does not insert releases automatically. Prefer the callback
APIs when exceptions could skip a manual release. To return an owner from
a scope, use `Buffer.with_scope_unique` and return `Buffer.retain result`.
An ordinary `with_scope` or `with_release` result loses uniqueness.

```ocaml
let first_output client executable host : Buffer.t @ unique =
  Buffer.with_scope_unique (fun scope ->
    let input = Buffer.of_bigarray_in scope client host in
    let outputs = Executable.run_in scope executable (stack_ [:input:]) in
    Buffer.retain (Iarray.get outputs 0) [@nontail])
```

### Execution results

- `Executable.run_map` releases scoped inputs as soon as execution finishes.
  Each output is borrowed by a callback and released before the next one.
  If a callback raises, all remaining outputs are released. This is useful
  when copying a batch of results back to the host.
- `Executable.run_owned` returns a unique list. Pattern match on it to
  obtain individual owners that you can borrow, release or pass on.
- `Executable.run_donating_async` takes the same inputs and returns the same
  owners as `run_donating`, without waiting for device execution. PJRT may
  apply backpressure when too many computations are pending. Use each
  pending result directly in another call, even as a donor. A host copy
  or `Buffer.await_ready` checks for errors in the dispatch and its input
  dependencies. Releasing the last result discards any unchecked errors.
- `Executable.run` and `run_iarray` return GC-managed arrays. Indexing
  yields an alias. To migrate code that released individual array elements,
  use `run_owned`, `run_map` or `run_in` instead.

### Measuring device memory

The last owner or in-flight operation to drop its reference destroys the
PJRT buffer. Device work can delay physical reuse. CUDA may reserve freed
pages in a pool, so process memory in `nvidia-smi` can stay high.
`Client.bytes_in_use` reports live device allocator bytes where supported.
`Buffer.reference_count` includes transient borrows and can change concurrently.
Neither value should be used for synchronization or to infer exclusive ownership.

## Buffer donation

When an update replaces a tensor, XLA can reuse the old device allocation.
Declare a possible alias with `Computation.build` or `Computation.tuple`.
Each zero-based parameter and output can appear in one pair, with matching
element type and dimensions. A single result has output index zero.

```ocaml
let compile_update client shape =
  let b = Builder.create "update" in
  let weights = Op.parameter b ~index:0 shape in
  let delta = Op.parameter b ~index:1 shape in
  let aliases = [ { Computation.parameter = 0; output = 0 } ] in
  Executable.compile client (Computation.build ~aliases (Op.sub weights delta))

let update executable (weights @ unique) (delta @ local) : Buffer.t @ unique =
  match Executable.run_donating executable [Donate weights; Borrow delta] with
  | [next] -> next
  | _ -> failwith "Expected one output"
```

`Donate` transfers ownership when the call begins, including on errors.
OxCaml rejects subsequent uses of that handle. `Borrow` preserves the
input. To keep the right to release a borrowed owner explicitly, call
`update executable weights (borrow_ delta)`.

Ordinary runs always protect their inputs, even when aliases are declared.
Donation also falls back to separate storage when another retained handle,
an active operation or a repeated argument still uses the allocation.
`Buffer.donated_parameter` reports which input PJRT consumed for an output.
Physical reuse depends on the backend and computation.

For temporary uploads, `Executable.run_map ~donate_inputs:true` offers
buffers owned by the input callback's fresh scope for donation. It leaves
buffers from an enclosing scope or the caller untouched.

## Binding design

[The OCaml interface](../lib/openxla.mli) exposes opaque handles. The
`ppx_c_bindings` generator emits C entry points from the OCaml bindings.
The private [C interface](../native/openxla.h) separates the OCaml stubs
from [the XLA C++ adapter](../native/openxla.cc).

Numeric scalar constructors take unboxed Ox values. Use
`Op.scalar_f32 builder #1.25s`, `Op.scalar_f64 builder #1.25`,
`Op.scalar_s32 builder #42l` or `Op.scalar_s64 builder #42L`.
For an existing boxed `float32`, pass `F32.unbox x`. To round an unboxed
double to single precision, pass `F32.of_f64 x`.

The bindings use `ox.kernel` for these types. Loading the full `ox`
library in the bytecode toplevel initializes `Native_witness`, which
requires a 64-bit native executable. Each scalar constructor has two C
entry points. Native code passes the number directly and the bytecode
stub unpacks it. Both allocate an operation handle.

Buffers and executables retain their client. Each operation retains its
builder. Use a fresh builder for each computation, and avoid concurrent
access to a builder. Transfers copy data. Execution waits for results
unless you use `Executable.run_donating_async`.
Compilation, transfers and execution release the OCaml runtime lock.
An active transfer or blocking execution holds a native reference to each
borrowed buffer until it finishes. For an asynchronous call, PJRT keeps
the device allocation alive after submission. You can immediately release
any remaining input owners. For independent release across domains, give
each domain its own handle using `Buffer.retain`.

Shapes store immutable dimensions. The `_iarray` operations can borrow
stack-allocated axes, operands and output roots. For example,
`Op.concatenate_iarray (stack_ [:x; y:]) ~axis:0` joins two operations,
and `Computation.tuple_iarray (stack_ [:x; y:])` returns them separately.
The array APIs still snapshot mutable caller data.
In particular, use `Executable.run_iarray` to avoid copying an input array
while keeping its elements rooted across the blocking call.
