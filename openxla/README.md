# ocaml-openxla

Build [OpenXLA](https://openxla.org/) computations in OCaml, compile them
for CPUs or NVIDIA GPUs, and run them on Bigarray data. Dune builds XLA
from the source pinned in [vendor/openxla](vendor/openxla).

The [API](lib/openxla.mli) covers arithmetic, comparisons, masking, batched
matrix products, slicing, dynamic updates, index selection,
[stable argsort and iota](test/indexing.ml), reshaping, broadcasting,
transposition, reductions, softmax, conversions, [bitcasts](test/bitcast.ml),
optimization barriers, and [loops and conditionals](test/control_flow.ml).
`Op.matmul_f32` accepts
bfloat16 matrices or vectors and keeps the result in float32.
It supports predicates, signed and unsigned 8- and 16-bit integers, signed
32- and 64-bit integers, float16, bfloat16, float32, and float64.

Experimental [ragged matrix products](test/ragged.ml) operate on consecutive
runs of rows with a different weight matrix per run. The forward and both
backward products support float32 and bfloat16. They require CUDA compute
capability 8.0 or later. XLA can use cuDNN or Triton for these operations.

`Op.nvfp4_dot` builds a CUDA product between rows of two matrices, with
one E4M3 scale per 16 E2M1 values. Pass ordinary float32 arrays for the
values and scales. If you already have E2M1 codes, `Op.packed_nvfp4_dot`
accepts two codes per unsigned byte, with the even column in the low nibble.
Keep the scales in float32. XLA selects the native cuDNN path on supported
Blackwell GPUs. Use `Op.round_f4e2m1fn` and `Op.round_f8e4m3fn` to inspect the
rounding on CPU or GPU. For FP8 gradients, `Op.round_f8e5m2` uses a wider
range of ±57,344 with two fraction bits. All three return float32 arrays.
Use `Op.decode_f8e4m3fn` to recover float32 values directly from unsigned
bytes that a kernel has already rounded to E4M3FN.

`Client.cuda_capability` returns the common CUDA compute capability when
PJRT reports one for every device. It returns `None` on CPU, when the
capability is unavailable, or when devices have different capabilities.

The experimental [`Op.unsafe_triton_call`](lib/openxla.mli) stages trusted
Triton IR for XLA to compile on CUDA. See the [two-output example](test/bindings.ml)
for the pointer order and launch configuration. Kernels that safely overwrite
an input can pair it with a result using `~aliases`. XLA can reuse a temporary
buffer or copy an input that still has other users. The caller is responsible
for all device memory accesses and synchronization within the kernel.
Reusing a caller's input also requires [buffer donation](docs/building.md#buffer-donation).

## Build

This early release targets Linux x86-64 and static shapes.
The bindings are part of the [Fox workspace](../README.md#building) and
remain independently installable. Run the commands here from `openxla/`
using the [locked OxCaml 5.4.0+ox setup](docs/building.md#ocaml-toolchain).
The native build needs Git, Python 3.9+, tar, curl, a C compiler, Bubblewrap with
network namespace support, and substantial disk space.

```sh
python3 tools/prepare.py   # One-time setup with network access
dune build                # Compiles offline
dune runtest
dune exec examples/vector_add.exe
# [5; 7; 9]
```

See the [build guide](docs/building.md) for installation, caching, and
[optional CUDA support](docs/building.md#cuda). If you already have the
matching native runtime, [install just the bindings with opam](docs/opam-release.md#try-an-installation).

## Use

Add `openxla` to your Dune library dependencies. Compile once and reuse the
executable with new input buffers.

```ocaml
open Openxla

let client = Client.cpu ()  (* or Client.gpu () with the CUDA plugin *)
let builder = Builder.create "add"
let shape = Shape.create_iarray F32 [:3:]
let x = Op.parameter builder ~index:0 shape
let y = Op.parameter builder ~index:1 shape
let executable = Executable.compile client (Computation.build (Op.add x y))

let add a b =
  Buffer.with_scope (fun scope ->
    let a = Buffer.of_bigarray_in scope client a in
    let b = Buffer.of_bigarray_in scope client b in
    let outputs = Executable.run_in scope executable (stack_ [:a; b:]) in
    Buffer.to_bigarray (Iarray.get outputs 0) ~kind:Bigarray.float32 [@nontail])
```

The returned Bigarray is a host copy. The scope releases all three device
buffers when the callback returns or raises. For explicit ownership,
`Buffer.release` consumes a unique handle. OxCaml checks that you only
borrow it before release and never use it afterwards. See the
[complete example](examples/vector_add.ml) and [buffer lifetime guide](docs/building.md#buffer-lifetimes).

For updates that can reuse an input allocation, pair that input with an
output at build time and pass `Donate` at execution time. The
[donation example](docs/building.md#buffer-donation) shows how to keep
other inputs available.

`Executable.run_donating_async` returns pending buffers that can feed the
next call directly. Use `Buffer.await_ready` or copy a result to the host
to wait for completion and check for execution errors. With the optional
[`openxla_async`](docs/async.md) package, `Openxla_async.ready buffer`
returns a `unit Deferred.Or_error.t` without blocking the scheduler.

To run the same computation on several devices, use
`Client.cpus ~count:2` or `Client.gpus ~devices:[: 0; 1 :] ()` and
`Executable.compile_replicated`. Upload each row of arguments to its local
device with `Buffer.of_bigarray ~device`. [The replica examples](test/replicas.ml)
show how to identify each replica with `Op.replica_id`, sum across replicas
with `Op.all_reduce_sum`, concatenate with `Op.all_gather`, distribute a sum
in slices with `Op.reduce_scatter_sum` and send values to selected peers with
`Op.collective_permute`.

Each collective also accepts `~groups`. For example,
`Replica_groups.create [: [: 2; 0 :]; [: 3; 1 :] :]` forms two independent
pairs. `Op.all_gather ~groups x ~axis:0 ~replicas:4` concatenates replica
2's slice then replica 0's slice on both members of the first pair.
`Op.replica_rank builder ~groups` gives replica 0 the rank 1. When supplying
permutation targets, use the ranks within a group. The executable still
needs four global replicas.

Use `Op.all_to_all ~groups x ~split_axis:1 ~concat_axis:0 ~replicas:4`
to exchange equal blocks. In each pair, rank 0 receives both left halves
and rank 1 receives both right halves, stacked in group order. Swapping
the two axes recovers the original tensors.

[Launch workers](docs/distributed.md) with
`openxla-run --devices 0,1 -- ./train.exe` for one OCaml process per GPU.
Use `--devices 0,1,2,3 --devices-per-process 2` for two processes with two
GPUs each. In either case, `Client.distributed_gpus_from_env ()` uses every
GPU assigned to its worker. Install the launcher separately with
`opam install ./openxla_run.opam --locked`.

For matrix products, ``Op.matmul ~precision:`Highest x w`` requests XLA's
highest operand precision. The default lets the backend choose and may
use TF32 for float32 inputs on NVIDIA GPUs. The same option applies to
`Op.dot` and `Op.matmul_f32`. The latter still returns float32 for bfloat16
operands.

To time an upload separately from execution, call `Buffer.await_ready` on
the uploaded buffer before starting the execution timer. This waits for
the device without transferring the result back to the host.

## License

MIT. This project grew out of a source-build experiment in
[ocaml-xla](https://github.com/mt-caret/ocaml-xla), originally developed by
[Laurent Mazare](https://github.com/LaurentMazare/ocaml-xla).
Dependencies retain their respective licenses.
