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

`Tensor.Typed.F32`, `F64` and `I64` operate on the same tensors with unboxed
scalars. For example, `Tensor.Typed.F32.of_iarray [: #1.0s; #2.0s :]` builds
a vector and `Value.of_f32 #1.0s` builds a scalar.

## JIT tracing

Fox traces the OCaml function once per input tree structure, shape and
element type. Later calls reuse that trace and its captured values, so
side effects in the function run only when Fox traces it.

Pass changing weights, learning rates and random keys as inputs.
If your function needs to read a reference on every call, use
`~retrace:true`. Fox can still reuse compiled code for equivalent traces.

## Examples

After [building](#building), train a small model from scratch. The first run
downloads and verifies the selected dataset. Append `-cuda` to run on the GPU.

```bash
opam exec -- dune exec example/fox_examples.exe -- nanogpt -train  # Tiny Shakespeare
opam exec -- dune exec example/fox_examples.exe -- whisper -train  # spoken digits
opam exec -- dune exec example/fox_examples.exe -- vit -train      # MNIST
opam exec -- dune exec example/fox_examples.exe -- gcn -train      # Cora
```

For an offline run, replace `-train` with `-check-training` to fit a synthetic
task, or omit it to check inference and gradients across backends.
See [training examples](example/README.md) for datasets, results, and the
separate MNIST classifier.

## First-class Fox functions

In this workspace, add `fox` and `fox_core` to your Dune libraries and
`ppx_fox` to your preprocessors. A training executable can use this stanza.

```lisp
(executable
 (name train)
 (libraries core fox_core fox)
 (preprocess (pps ppx_jane ppx_fox)))
```

`let%fox` packages a function with its input and output descriptions.
`[@@deriving fox]` gives a record named `t` a `fox_spec` and the two
conversions required by `Treeable.S`. A model can then travel through JIT
and differentiation without passing its dictionary at each call.

```ocaml
open Fox_core

module Model = struct
  type t =
    { w : Value.t [@shape [features]]
    ; bias : Value.t [@shape []]
    }
  [@@deriving fox]
end

let%fox predict
  (model : Model.t)
  (x : Value.t [@shape [batch; features]])
  : (Value.t [@shape [batch]])
  =
  let y = Value.matmul x model.w in
  Value.add y (Value.broadcast model.bias ~dims:(Value.dims y))
;;

let%fox loss
  (model : Model.t)
  (x : Value.t [@shape [batch; features]])
  (y : Value.t [@shape [batch]])
  : (Value.t [@shape []])
  =
  let diff = Value.sub (Fox.Fn.call predict (model, x)) y in
  Value.sum (Value.mul diff diff)
;;

let train_step = loss |> Fox.grad_and_value ~wrt:[%wrt? (model, _, _)] |> Fox.jit
```

Here `loss` has type `(Model.t * Value.t * Value.t -> Value.t) Fox.Fn.t`.
Call `train_step (model, x, y)` to obtain the loss and a gradient of type
`Model.t`. Construct the jitted function once and reuse it across batches.
[MNIST](example/mnist.ml) uses this pattern with six parameter tensors.

- `Fox.Fn.call` runs under the surrounding Fox handler. Use
  `eval ~f:(fun () -> Fox.Fn.call loss (model, x, y))` for eager execution.
- `Fox.Fn.signature` exposes the name, symbolic schemas and requirements.
  `Fox.Fn.input` and `Fox.Fn.output` return the typed specs.
  `Fox.Fn.trace fn ~in_tree_def` produces the existing `Expr.t`.
- `Fox.grad` and `Fox.grad_and_value` require a float scalar result.
- `Fox.jvp` takes a primal and an input tangent. `Fox.vjp` takes a primal
  and an output cotangent.
  Both return a Fox function that produces the value and derivative.

### Local functions

Use `let%fox ... in ...` inside an OCaml expression to capture values from
the surrounding scope. You can return the resulting Fox function and
transform it later.

```ocaml
let make_scaled scale =
  let%fox scaled (x : Value.t) : Value.t = Value.mul x scale in
  scaled
;;

let run = make_scaled (Value.of_float 3.) |> Fox.grad ~wrt:Fox.Wrt.all |> Fox.jit
```

For a scalar input, `run` returns the derivative with respect to `x`,
which is 3. Only explicit inputs appear in the local function's signature
and can be selected by its `~wrt`. If a local function captures an input of
an enclosing Fox function, gradients of the enclosing function still flow
through that capture.

### Choosing which inputs to differentiate

Choose `~wrt` when applying the gradient transformation. Each variable in
`[%wrt? ...]` selects its position. The names are local to the pattern and
can differ from the function's parameter names. Each `_` excludes that
position from differentiation. Its value can still change between calls
and affect the gradient.

| Selection for `loss` | Gradient type |
| --- | --- |
| `~wrt:[%wrt? (model, _, _)]` | `Model.t` |
| `~wrt:[%wrt? (model, _, y)]` | `Model.t * Value.t` |
| `~wrt:Fox.Wrt.all` | `Model.t * Value.t * Value.t` |

Patterns can nest pairs and triples, as in `[%wrt? (x, (_, bias))]`.
Each tuple keeps selected components in order and unwraps a single
remaining component. Select at least one input. A variable selects a
whole subtree, including its shape contract and dictionary. Tuple
patterns require specs built with `Fox.Spec.pair` or `Fox.Spec.triple`,
which `let%fox` generates for tuple inputs.

### Shape contracts

Each call binds dimension names from input axes in a fresh environment.
Repeated names must agree across arguments and record fields. An empty
shape `[]` means scalar. Omitting `[@shape]` leaves the rank and sizes open.
Input checks run before the body and output checks run after it. During JIT
these checks run while tracing, before XLA compilation or execution. The
existing XLA path accepts float inputs and retraces on every call to observe
changing captures.

Use leading `[@static]` parameters to construct a specialized function.
For example, `Fox.jit (chunk 4)` accepts a vector whose length is divisible
by four.

```ocaml
let%fox chunk
  (size : int [@static])
  (x : Value.t [@shape [n]])
  : (Value.t [@shape [n / size; size]])
  =
  Value.reshape x ~dims:[: -1; size :]
[@@requires n mod size = 0]
;;
```

Dimension expressions support nonnegative integers, names, `+`, `-`, `*`,
integer `/` and `mod`. Requirements are equalities joined with `&&`. Bind
each variable on at least one bare input axis or supply it as a static
integer. Fox evaluates expressions once the variables are known. It cannot
infer `h` and `w` from a product `h * w` alone.

### Without the PPX

```ocaml
let norm_squared =
  Fox.Fn.create
    ~name:"norm_squared"
    ~input:(Fox.Spec.tensor [ Var "n" ])
    ~output:Fox.Spec.scalar
    (fun x -> Value.sum (Value.mul x x))
;;
```

The PPX supports top-level and local nonrecursive bindings with one to three
unlabelled dynamic arguments and explicit parameter and result types.
Group larger inputs into records. It resolves `Value.t`, `Module.t` via
`Module.fox_spec`, pairs and triples. Use `[@fox.spec my_spec]` for a custom
type, including a legacy dictionary wrapped with
`Fox.Spec.tree (module My_treeable)`. See [the frontend tests](test/test_fn.ml)
for examples and [the inline expansions](test/test_deriving_fox.ml) for
the signature and implementation generated by `[@@deriving fox]`.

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

If you already built the [pinned revision](https://github.com/mt-caret/ocaml-openxla/tree/cc80a6c94a73a50bfe2b4df8891d66a369ae112f)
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
Use a compiled function and its device values from one domain at a time.

JIT results stay on the device by default, including on CPU. Pass them directly
to another JIT call on the same client. Printing, `Value.to_tensor_exn` and
ordinary eager operations copy data back on demand. Fox runs eager operations
on the host even when the JIT targets CUDA. Use ``~result:`Host`` to request host
results directly. To track copies, create a counter with `Fox_jit.Transfers.create ()`
and pass it as `~transfers`.

For training loops, donate the old weights and optimizer state when the next
step replaces them. OpenXLA can reuse their allocations, which reduces both
peak memory and GC work. Call `Fox_jit.release` for immediate cleanup of other
buffers. The bindings also report buffer sizes to OxCaml's GC on CPU and CUDA.
The GC reclaims dropped buffers automatically, with timing that depends on
the runtime settings.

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

Follow the [CUDA build guide](https://github.com/mt-caret/ocaml-openxla/blob/cc80a6c94a73a50bfe2b4df8891d66a369ae112f/docs/building.md#cuda)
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
