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

let%fox gradient
  (x : (Value.t[@shape [ batch; tokens; features ]]))
  (indices : (Value.t[@shape [ selected ]]))
  : (Value.t[@shape [ batch; tokens; features ]])
  =
  let%fox objective (x : (Value.t[@shape [ batch; tokens; features ]]))
    : (Value.t[@shape []])
    =
    let keys = Value.gather x ~dim:1 ~indices in
    let scores = Value.matmul x (Value.transpose keys) in
    Value.matmul (Value.softmax scores ~dim:(-1)) keys |> Value.sum
  in
  (Fox.grad objective [@fox]) x
;;

let run = Fox.jit gradient

let x =
  Tensor.normal ~dims:[: 2; 4; 8 :] ~rng:(Splittable_random.of_int 42) ()
  |> Value.of_tensor
;;

let dx = run x (Value.indices [: 2; 0; 2 :])
```

`Value.indices` creates an Int64 vector. An index tensor of any rank replaces
the selected axis with its own dimensions. For example, gathering rows of an
embedding table with `[batch; time]` token IDs produces `[batch; time; width]`.
Invalid indices raise by default. The underlying gather and scatter-add
both clamp to the nearest endpoint, so the operations remain transposes.

`Value.update_slice base ~dim ~start ~update` overwrites a contiguous
interval in a copy of `base`. The start is a scalar Int64 tensor, so the
same compiled program can write different positions. The whole interval
must fit. With index checks disabled, Fox moves the start to the closest
position where the full update fits.

For Int64 uploads up to 1 MiB, Fox can record the maximum when every
index is nonnegative. This works for direct JIT inputs and explicit
`Fox_jit.device_put` calls. `Fox.jit` can use this bound even after
slicing and reshaping a batch. When the bound proves every index valid,
the index check needs no download. Otherwise Fox checks the actual device
indices. Changing only the IDs selects between at most two executables.
All batches needing device index checks share one fallback. For trusted
inputs, `~check_indices:false` skips index validation. Invalid indices
still clamp and shape checks still run.

Packed attention with fewer document slots than tokens per row always
checks document capacity, even with `~check_indices:false`. Either check
reads one Boolean from the device. When both are needed, Fox transfers the
two Booleans together. The call waits for that result even with
``~dispatch:`Async``.

Fox supports `Float` (float64), `Float32`, `Bfloat16`, `Bool` and `Int64`. Only floating-point
values have tangents. Typed `Float32` tensors use OxCaml's native `float32` scalars.
For example, `Tensor.of_list Float32 [ 1.0s; 2.0s ]` builds a vector and
`Value.of_float32 1.0s` builds a scalar. Use `Value.scalar_like x 1.` to match
the precision of `x`. Mixing precisions raises an error.

Use `Value.cast x Bfloat16` to store weights in two bytes per element on the
host and device. With two Bfloat16 inputs, `Value.matmul` accumulates in
Float32 and returns Bfloat16 by default. Request a Float32 result explicitly
to keep the extra precision. `Fox_nn.linear` also accepts `~out_type`, and
its bias must match the output type.

```ocaml
Value.matmul ~out_type:(T Float32) (Value.cast x Bfloat16) (Value.cast w Bfloat16)
```

Keep master weights and optimizer state in Float32. For this mixed product,
XLA receives a Bfloat16 dot with a Float32 result. The derivative uses Float32
products to retain the precision of the incoming cotangent. Gradients round
to Bfloat16 at the operands, then widen back to Float32 through the explicit
casts. The pinned OpenXLA build preserves that intermediate rounding on
CPU and CUDA. Use Float32 inputs throughout to avoid Bfloat16 rounding
on every backend.

`Tensor.Typed.F32`, `F64` and `I64` operate on the same tensors with unboxed
scalars. For example, `Tensor.Typed.F32.of_iarray [: #1.0s; #2.0s :]` builds
a vector and `Value.of_f32 #1.0s` builds a scalar.

When one matrix is shared across every batch, reverse mode computes its
gradient in one matrix product over the batch and row axes. This avoids a
gradient buffer per batch element. The order of floating-point sums can
change. For Bfloat16 inputs the shared gradient now rounds once, after
accumulating all the rows. To round each batch gradient separately before
summing, apply `Value.broadcast` to the shared matrix before `Value.matmul`.

Matrix products accept an optional XLA precision request. Use
``Value.matmul ~precision:`Highest x w`` for the highest available operand
precision in the forward and backward passes. The default lets XLA choose
and can use TF32 on NVIDIA GPUs. The setting leaves tensor types unchanged.
The [GPT benchmark](benchmarks/gpt/README.md) requests the highest precision
on every backend.

### Grouped queries and packed documents

The [attention functions](lib/nn/fox_nn.mli) take separate queries, keys
and values with shape `[batch; time; heads; depth]`. For example, with
eight query heads and two key/value heads, each group of four queries
shares one key/value head. Use one key/value head for multi-query attention.

Use `Fox_nn.grouped_causal_attention` for a single sequence per row or
`Fox_nn.document_attention` for several. A Boolean `document_starts`
marks where each new document begins. Reset other history such as n-grams
separately and exclude next-token targets across boundaries. The
[packed training example](example/gpt/speedrun/README.md#training-on-packed-documents)
shows this on CPU. The throughput benchmark still permits attention across
document boundaries.

For BF16 on CUDA, `fused_grouped_causal_attention` and
`fused_document_attention` use cuDNN and support an optional sliding
window. The latter reserves `batch * slots_per_row` document slots across
the batch. Overflow raises even if index checks are disabled. Use the
dense functions for forward-mode or higher derivatives. For deterministic
packed-document gradients on SM8x and SM12x GPUs, use the portable path.

## JIT tracing

Fox traces the OCaml function once per input tree structure, shape and
element type. Later calls reuse that trace and its captured values, so
side effects in the function run only when Fox traces it. Fox embeds host
captures of up to 1,024 bytes as literals. It uploads larger captures once
per trace. Keep captured device values live while the trace needs them.

Pass changing weights, learning rates and random keys as inputs.
If your function needs to read a reference on every call, use
`~retrace:true`. Fox can still reuse compiled code for equivalent traces.

### Inspecting the CUDA classifier loss

Pass `~print_hlo:true` to see the HLO on stdout. For CUDA, Fox also writes
loss kernel decisions to stderr when lowering a recognized normalizer.
Each decision includes the kernel name and the common CUDA capability
(`()` if unknown or mixed). It applies to the trace and its compiled uses.

A selected `sparse_loss` combines target selection with the pullback.
The diagnostic reports the rows, classes per row, block size, number of
targets per row, class offset layout, cap and whether the gradient may
reuse the logits buffer. A `separate` decision gives the first failed
condition. For example, above 65,536 classes the sparse rewrite declines
and an explicit `online_log_softmax` still computes the row statistics.
The ordinary sparse gather must select one to four classes on the last
axis. Multiple targets or class offsets require a matching capped pullback.
Graphs without a recognized normalizer emit no loss diagnostics.

### Compiled loops and branches

`Fox.scan` compiles a `let%fox` step into a single XLA loop over the leading
axis. Each step receives the current `~carry` and one `~input` slice and
returns the next `~carry` and one `~output`. The loop returns the final
`~carry` and the stacked `~outputs`.

```ocaml
open! Core
open! Fox_core

let%fox prefix ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
  : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
  =
  let carry = Value.add carry input in
  ~carry, ~output:carry
;;

let run = Fox.scan prefix
let xs = Value.of_tensor (Tensor.of_list Float [ 1.; 3.; 2. ])
let ~carry:total, ~outputs:sums = run ~init:(Value.of_float 0.) xs
(* total is 6 and sums contains [1; 4; 6]. *)
```

The step's `~carry` contract checks the initial state when Fox traces the
loop. The state can be a tree. Its structure, shapes and element types stay
fixed throughout the loop. An empty input returns the initial state and an
empty stack of outputs.

`Fox.cond ~on_true ~on_false ()` accepts two `let%fox` functions with the
same arguments and output structure. Pass the resulting function a scalar
Bool via `~predicate` followed by the branch arguments. Fox traces both
branches and checks their output shapes and types. Only the selected
branch contributes runtime bounds checks, including for captured indices.

Both `Fox.cond` and `Fox.scan` check indices by default. A scan combines the
checks from all executed iterations into one host read. Pass
`~check_indices:false` to skip only the index check. Out-of-range indices
still clamp to the nearest endpoint. Packed document capacity checks,
shape checks and type checks remain active.

Use `Fox.scan` and `Fox.cond` as the outermost compilation step. You can
compute a gradient inside a step or branch. Differentiating the compiled
call and nesting it inside `jit` are unsupported.

Inside a Fox function use `Fox.Control.scan`. It stages the step once and
lowers to a loop inside the surrounding executable. The input and output
can be trees of stacked tensors. Return `~output:()` to store no outputs.
For example, use the same `prefix` step to differentiate a running total.

```ocaml
let%fox total (xs : (Value.t[@shape [n]])) : (Value.t[@shape []]) =
  let ~carry, ~outputs:_ =
    Fox.Control.scan prefix ~init:(Value.scalar_like xs 0.) xs
  in
  carry
;;

let push = Fox.jit (Fox.jvp total)
let gradient = Fox.jit (Fox.grad total)
```

A step may capture tensors from the enclosing function. Fox passes these
values to each iteration as loop invariants. Tangents follow floating-point
leaves, including initially constant state that can acquire a tangent later.
Boolean and integer leaves travel only in the primal.

Reverse mode runs a second loop backwards. It reads cotangents of the final
carry and the stacked outputs, writes each input gradient at its original
position, and sums contributions to shared weights. To trade computation
for memory, use `Fox.Control.scan (Fox.remat step) ~init inputs`. Each step
can then recompute its intermediate values from the pre-step carry and its
slice of the original inputs. This includes custom VJP residuals computed
from those values. Fox retains required collective results. Returned
output stacks still take space.

Use `Fox.Control.cond ~predicate ~on_true ~on_false` inside the function
for a scalar Boolean decision. Pass the arguments just as you would to
either branch. Both branches trace with the same inputs and must return
matching trees, shapes and types. Only the selected branch runs. Its index
checks and pullback follow the same predicate. In replicated computations,
keep collectives outside these branches so replicas stay in sync.

On CUDA, Fox can fuse online sparse cross entropy with its pullback
within a sequence of primitive operations. A scan, conditional or replay
boundary between them prevents that fusion. A loop body or branch can
also fuse its own loss and pullback.

## Examples

The [training libraries](lib/README.md) provide neural network layers, optimizers,
losses, random keys and checkpoints. The [six-layer GPT](example/gpt/README.md)
trains 10.7 million parameters and can resume training or generate text from
a saved checkpoint.

The [nanoGPT trainer](example/gpt/nanogpt/README.md) follows the original
Shakespeare and 124M GPT-2 recipes. See the [B300 comparison](benchmarks/nanogpt/throughput.md)
for training throughput, validation curves and commands to run both Fox
and the compiled PyTorch reference.

The [DeepSeekMoE example](example/deepseek_moe/README.md) trains a mixture
of experts from scratch. Try the small decoder on CPU, or run the
[28-layer model](example/deepseek_moe/README.md#exercise-all-28-layers)
on a large CUDA GPU with the original tokenizer and all 16.38B parameters.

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

Add `fox` and `fox.core` to your Dune libraries and `fox.ppx` to your
preprocessors. A training executable can use this stanza.

```lisp
(executable
 (name train)
 (libraries core fox.core fox)
 (preprocess (pps ppx_jane fox.ppx)))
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
  ({ w; bias } : Model.t)
  (x : Value.t [@shape [batch; features]])
  : (Value.t [@shape [batch]])
  =
  let y = Value.matmul x w in
  Value.add y (Value.broadcast bias ~dims:(Value.dims y))
;;

let%fox loss
  (model : Model.t)
  (x : Value.t [@shape [batch; features]])
  (y : Value.t [@shape [batch]])
  : (Value.t [@shape []])
  =
  let prediction : Value.t [@shape [batch]] = (predict [@fox]) model x in
  let diff = Value.sub prediction y in
  Value.sum (Value.mul diff diff)
;;

let%fox train_step
  (model : Model.t)
  (x : Value.t [@shape [batch; features]])
  (y : Value.t [@shape [batch]])
  : value:(Value.t [@shape []]) * gradient:Model.t
  =
  let%fox objective (params : Model.t) : Value.t =
    (loss [@fox]) params x y
  in
  (Fox.grad_and_value objective [@fox]) model
;;

let run_step = Fox.jit train_step
```

Bind `let ~value:loss, ~gradient = run_step model x y in …` to obtain the loss
and a gradient of type `Model.t`. The local `objective` takes the model as
its only argument and captures `x` and `y`. Both remain runtime inputs to
`train_step`, so you can reuse the same jitted function across batches.
[MNIST](example/mnist.ml) uses this pattern with six parameter tensors.
Its `linear` function checks that the input width matches the weight matrix
and the bias matches the output width at each of the three layers.

- `(loss [@fox]) model x y` calls the checked function under the surrounding
  Fox handler. Use `eval ~f:(fun () -> (loss [@fox]) model x y)` for eager
  execution. Unmarked `loss` remains a Fox function for transformations.
- `Fox.Fn.signature` exposes the name, symbolic schemas and requirements.
  `Fox.Fn.input` and `Fox.Fn.output` return the typed specs.
  `Fox.Fn.trace fn ~in_tree_def` produces the existing `Expr.t`.
- `Fox.grad` and `Fox.grad_and_value` require a float scalar result. Both
  differentiate every explicit input. The gradient has the same structure
  and shape contract as the input. `Fox.grad_and_value` returns the pair
  `(~value, ~gradient)`.
- `Fox.jvp` takes a primal and an input tangent and returns
  `(~value, ~tangent)`. Both components have the output structure.
- `Fox.vjp` takes a primal and an output cotangent and returns
  `(~value, ~cotangent)`. The cotangent has the input structure.

The lower-level `Fox_core.jvp` and `Fox_core.grad_and_value` functions and
their single-tensor variants use the same result labels as the Fox transforms.

### Calling conventions

`(f [@fox])` expands to `Fox.Fn.curried f`. It works with local functions,
module paths, aliases, and expressions such as `(chunk 4 [@fox])` after
supplying static parameters. The resulting OCaml function supports partial
application and reordering of labelled arguments. Fox checks the contract
when all dynamic arguments have been supplied.

You can destructure a record or tuple directly in a `let%fox` or `fun%fox`
parameter. In `predict`, `({ w; bias } : Model.t)` takes one model. The
gradient of `loss` with respect to that model still has type `Model.t`.
Fox checks the entire input, including fields omitted by the pattern.
Diagnostics use the argument label, then
the variable or `as` alias, then the dynamic argument position. For example,
`predict` reports `arg1.bias`, while `~model:({ w; bias } : Model.t)` would
report `model.bias`.

`Fox.jit f` preserves the argument order, labels, and currying of the
`let%fox` declaration. Use `Fox.jit_uncurried f` to pass the inputs together
in the same form as `Fox.Fn.call`.

```ocaml
let%fox affine ~(scale : Value.t) (x : Value.t) ~(bias : Value.t) : Value.t =
  Value.add (Value.mul scale x) bias
;;

let run_affine = Fox.jit affine
let shifted = run_affine ~bias:(Value.of_float 1.)
let run_tuple = Fox.jit_uncurried affine
```

| Declaration | Curried call | Tupled call |
| --- | --- | --- |
| Positional | `(loss [@fox]) model x y` | `Fox.Fn.call loss (model, x, y)` |
| Mixed | `(affine [@fox]) ~bias ~scale x` | `Fox.Fn.call affine (~scale, x, ~bias)` |

`shifted ~scale x` and `run_tuple (~scale, x, ~bias:(Value.of_float 1.))`
give the same result. Tuples use declaration order and retain the labels of
named arguments. A single argument passes through directly. Use
`Fox.Fn.tupled f` where a signature requires `'f Fox.Fn.t` or to explicitly
group all the arguments before transforming a function.

`Fox.grad` and `Fox.grad_and_value` preserve the original arguments, including
labels and partial application. The gradient itself has the input structure.

| Curried call | Result |
| --- | --- |
| `Fox.jit (Fox.grad loss) model x y` | `(dmodel, dx, dy)` |
| `Fox.jit (Fox.grad affine) ~scale x ~bias` | `(~scale:ds, dx, ~bias:db)` |
| `Fox.jit (Fox.grad_and_value affine) ~scale x ~bias` | `(~value, ~gradient:(~scale:ds, dx, ~bias:db))` |
| `Fox.jit (Fox.jvp affine) ~scale x ~bias ~tangents` | `(~value, ~tangent)` |
| `Fox.jit (Fox.vjp affine) ~scale x ~bias ~cotangents` | `(~value, ~cotangent:(~scale:ds, dx, ~bias:db))` |

The same calls work under a Fox handler, e.g. `(Fox.grad loss [@fox]) model x y`.
For a directional derivative, pass the direction as one extra labelled argument.
`Fox.jit (Fox.jvp affine) ~scale x ~bias ~tangents` takes a tangent tuple
`(~scale:ds, dx, ~bias:db)`. For `Fox.vjp`, pass `~cotangents` matching the
output instead. This also works for `Fox.jvp (Fox.grad affine)`.

`Fox.jit_uncurried (Fox.jvp affine)` takes `((~scale, x, ~bias), tangents)`.
If you apply another JVP or VJP to a JVP or VJP, pass that whole pair as
the first argument, followed by the new direction.

### Choosing which inputs to differentiate

Pass the values you want gradients for as arguments to a local `let%fox`
function. Capture the remaining values from the surrounding scope.
For example, `Fox.grad loss` gives gradients for the model, features, and
targets. To differentiate only the model and targets, capture `x`.

```ocaml
let gradients_for x =
  let%fox objective (model : Model.t) (y : Value.t) : Value.t =
    (loss [@fox]) model x y
  in
  Fox.grad objective
;;
```

Use `fun%fox` for a one-off objective. This version of the training step
captures the batch and differentiates only the model.

```ocaml
let step_for x y =
  Fox.grad_and_value (fun%fox[@name "objective"] (params : Model.t) : Value.t ->
    (loss [@fox]) params x y)
;;
```

`[@name "objective"]` sets the name shown by `Fox.Fn.signature` and in
contract failures. Omit it to use the source file, line and column.
OCamlformat can also print this as `[%fox fun [@name "objective"] …]`.
An inline function accepts `[@requires …]` on the `fun` in the same way
a named binding accepts `[@@requires …]`.

You can also return a local Fox function and transform it later.

```ocaml
let make_scaled scale =
  let%fox scaled (x : Value.t) : Value.t = Value.mul x scale in
  scaled
;;

let run = make_scaled (Value.of_float 3.) |> Fox.grad |> Fox.jit
```

For a scalar input, `run` returns the derivative with respect to `x`,
which is 3. A capture is fixed for the inner derivative. If the captured
value is an input of an enclosing Fox function, differentiating that
outer function can still propagate gradients through the capture.

### Defining an operation

Use [`Fox.Primitive`](lib/README.md#external-primitives) to add a pure operation
with its own backend implementations. Declare it once at module scope, give
it a shape rule and pass the tensors as explicit operands. A
[`let%fox` wrapper](test/primitives/test_primitive.ml) gives callers the same
checked interface as a built-in layer.

### Custom derivatives

`Fox.custom_jvp` attaches a linear tangent rule to a descriptor. For example, the
following straight-through estimator clamps negative inputs in the forward pass
and propagates the entire incoming tangent through the clamp.

```ocaml
let%fox clamp (x : (Value.t[@shape [n]])) : (Value.t[@shape [n]]) =
  Value.maximum x (Value.broadcast (Value.scalar_like x 0.) ~dims:(Value.dims x))
;;

let%fox straight_through
  ~(input : (Value.t[@shape [n]]))
  ~(primal : (Value.t[@shape [n]]))
  ~(tangent : (Value.t[@shape [n]]))
  : (Value.t[@shape [n]])
  =
  let _ = input, primal in
  tangent
;;

let clamp_st = Fox.custom_jvp clamp ~tangent:straight_through
```

The rule receives the packed inputs, the result of the primal, and the input
tangents. It must return the output's tree, shapes and floating-point types.
`Fox.grad` and `Fox.vjp` transpose this map. Coefficients and selection
predicates may depend on primal values. Fox checks linearity conservatively,
rejecting products of two tangents and comparisons on tangents. Pass traced
tensors explicitly to the descriptor. Static configuration can stay in a
closure. The usual `Fox.jit` purity and retracing rules apply.

Use `Fox.custom_vjp` when you have an explicit pullback. The forward rule
computes the same output as the original function and returns the residual
tree needed by the backward rule.

```ocaml
let%fox cube (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  Value.O.(x * x * x)
;;

let%fox save (x : (Value.t[@shape []]))
  : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
  =
  let square = Value.mul x x in
  ~value:(Value.mul square x), ~residuals:square
;;

let%fox pull
  ~(residuals : (Value.t[@shape []]))
  ~(cotangents : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  Value.scale (Value.mul residuals cotangents) 3.
;;

let custom_cube =
  Fox.custom_vjp cube ~residuals:Fox.Spec.scalar ~forward:save ~backward:pull
;;
```

Every live call accumulates all its output cotangents before applying the
pullback once, passing zero for each unused output. Inside `Fox.remat`, a
pullback recomputes residuals made from replayable operations. It keeps
values such as collective results that cannot be replayed. Higher derivatives
preserve the dependence on the primal. Calling `Fox.jvp` or
`Fox_core.linearize` directly on a VJP-only rule raises an error.

### Replica collectives

[Data-parallel training](lib/jit/parallel.md) uses `Fox.pmap ~client step`
to run one copy of a function per device. Pass an immutable array with one
packed input per local device. The result has the same outer structure.
For equal-sized batches, average gradients across replicas before clipping
and updating the replicated weights. [The regression example](example/data_parallel)
runs on two CPU devices, two GPUs in one process, or several GPU workers
with `openxla-run`. [The nanoGPT trainer](example/gpt/nanogpt/README.md#train-on-several-gpus)
also supports both GPU modes with local accumulation, global gradient averaging
and one checkpoint shared by all workers.

Use `Fox.Parallel.psum x` to sum corresponding elements across replicas or
`Fox.Parallel.pmean x` to average floating-point values, for example a
gradient leaf from equal-sized local batches. Each replica gets the same
result, with the original shape and type. A Bfloat16 reduction computes
the sum and any division in Float32 before rounding once. Both reductions
are their own transposes.

`Fox.Parallel.axis_index ()` gives the zero-based global replica number as
an Int64 scalar. Each replica must participate in the same collectives in
the same order. Ordinary `Fox.jit`, eager evaluation and Torch have one
replica, so the index is zero and the reductions are identities.

### Activation checkpointing

Use `Fox.remat` on each block of a deep model so the backward pass can
recompute and release one block at a time. A single checkpoint around the
whole loss can leave peak memory unchanged or even increase it, since
replay can keep all the intermediate tensors live together.

```ocaml
let%fox block
  ~(weight : (Value.t[@shape [width; width]]))
  (x : (Value.t[@shape [batch; width]]))
  : (Value.t[@shape [batch; width]])
  =
  Value.add x (Value.tanh (Value.matmul x weight))
;;

let checkpointed = Fox.remat block

let%fox forward
  ~(first : (Value.t[@shape [width; width]]))
  ~(second : (Value.t[@shape [width; width]]))
  (x : (Value.t[@shape [batch; width]]))
  : (Value.t[@shape [batch; width]])
  =
  let apply = checkpointed [@fox] in
  x |> apply ~weight:first |> apply ~weight:second
;;
```

For a plain OCaml function, use `Fox_core.remat ~f:block x`. Only the
innermost reverse pass drops intermediate results. When differentiating
a gradient, checkpoint the gradient function as well to save memory.

Use ``Fox.remat ~policy:`Save_products block`` to retain dense and grouped
matrix products and fused attention. This trades more memory for less
recomputation. For instance, a routed feed-forward layer can rebuild its
input permutation and activations without repeating the matrix products.
The plain-function equivalent is `Fox_core.remat_with_policy`. An outer
checkpoint determines the policy for any nested checkpoints.

Fox records tensor operations within the block. Each pullback recomputes
the intermediate values it needs from the block inputs and captures.
Fox retains collective outputs by default to avoid repeating communication.
A sharded layer can [replay a selected gather](lib/jit/parallel.md) by
passing `~replay_in_remat:true` to `Fox_nn.gather_shards`.
Keep those values unchanged until the pullback finishes. Nested checkpoints
share the outer block. During reverse mode, the JIT passes the block's
external tensor inputs through one barrier. Both recomputation and the
gradient operations then wait for the incoming gradients. XLA can still
schedule work early when the gradients are constant or hidden by another
differentiation pass. When blocks share a weight matrix, XLA can also
combine several matrix products into one large temporary. Measure peak
memory on the target device.

### Shape contracts

Each call binds dimension names from input axes in a fresh environment.
Repeated names must agree across arguments and record fields. An empty
shape `[]` means scalar. Omitting `[@shape]` leaves the rank and sizes open.
Input checks run before the body and output checks run after it. Inside
`let%fox`, annotate an intermediate tensor with
`let hidden : Value.t [@shape [batch; 128]] = ... in`. Fox checks its shape
as soon as the binding is evaluated, using the same input dimensions and
static parameters as the result contract. A nested `let%fox` gets a fresh
environment. Local checks stay out of `Fox.Fn.signature`.

All three checks run during eager evaluation and tracing. By default,
`Fox.jit` and `Fox.jit_uncurried` check each distinct typed input tree once.
Supplying an optional tensor and omitting it produce separate traces.
Use `~retrace:true` to [read changing captures](#jit-tracing) on each call.
Both JIT forms forward the client, result location, transfer tracker and
donation options to [Fox_jit.jit](lib/jit/fox_jit.mli).
The donation callback receives the packed input in declaration order.

Use leading `[@static]` parameters to construct a specialized function.
Each integer bound by a static pattern can appear in shape expressions.
For example, `Fox.jit (chunk 4)` accepts a vector whose length is divisible
by four.

```ocaml
let%fox chunk
  (size : int [@static])
  (x : Value.t [@shape [n]])
  : (Value.t [@shape [n / size; size]])
  =
  Value.reshape x ~dims:[: -1; size :]
[@@requires size > 0 && n mod size = 0]
;;
```

Dimension expressions support nonnegative integers, names, `+`, `-`, `*`,
integer `/` and `mod`. Requirements compare dimensions with `=`, `<>`, `<`,
`<=`, `>` or `>=`. Join comparisons with `&&`. Fox checks them left to
right, stopping at the first failure. In `chunk`, `size > 0` guards the
modulo and division.

Bind each variable on at least one bare input axis or supply it as a static
integer. Fox evaluates expressions once the variables are known. It cannot
infer `h` and `w` from a product `h * w` alone.

### Optional arguments

The [shared model layers](example/models/layers.ml) use optional arguments
at two different points. Static options such as `?bias` and `?causal` select
the layer configuration. OCaml applies their defaults when the positional
`params` argument completes the specialization. Dynamic options such as
`?memory` supply tensor inputs to the resulting function.

```ocaml
let project = Layers.linear ~seed:1 ~width:32 params
let decode = Layers.block ~causal:true ~seed:5 ~heads:4 params
let run = Fox.jit decode

let self_attention = run x
let cross_attention = run ~memory x
```

Put a positional argument after the optional arguments in each group.
Bind `let run = Fox.jit f` before calling `run x` so OCaml sees the optional
labels when it type-checks the call. This also lets calls reuse the JIT cache.

In a `let%fox` binding, write `?(bias : (bool[@static]) = true)` for a
defaulted configuration flag. A dynamic argument binds an option in the
body. Put its shape on the payload, as in
`?(memory : (Value.t[@shape [batch; source; channels]]) option)`.
The corresponding `val%fox` arguments are `?bias:(bool[@static])` and
`?memory:(Value.t[@shape [batch; source; channels]])`. Only static arguments
accept default expressions. For a tensor, handle `None` in the body.

`Fox.jit_uncurried decode` takes `(~memory:None, x)` or
`(~memory:(Some memory), x)`. An absent input contributes no tensor leaves
and binds no dimensions. A supplied input participates in shape checks
and differentiation. Gradients keep the same option structure, and JVP
tangents must match it.

### Matching any number of leading axes

`[@shape prefix @ [inputs]]` binds the last axis to `inputs` and all the
preceding axes to `prefix`. The prefix may be empty. For example, the
[MNIST linear layer](example/mnist.ml) can project vectors, batches, or
sequences with one declaration.

```ocaml
let%fox linear
  ~(h : Value.t [@shape [inputs; outputs]])
  ~(b : Value.t [@shape [outputs]])
  (x : Value.t [@shape prefix @ [inputs]])
  : (Value.t [@shape prefix @ [outputs]])
  =
  let y = Value.matmul x h in
  Value.add y (Value.broadcast b ~dims:(Value.dims y))
;;
```

With weights of shape `[64; 10]`, the same `Fox.jit linear ~h ~b` accepts
`[64]`, `[32; 64]`, and `[32; 128; 64]`. The results have shapes `[10]`,
`[32; 10]`, and `[32; 128; 10]` respectively. Matmul broadcasts batch axes.
`Value.add` requires equal shapes, so the bias broadcast is explicit.

Use `[@shape prefix]` to bind an entire shape, including a scalar's empty
shape. Reusing a prefix requires exactly the same axes in the same order.
The prefix must be bound by an input before it can be checked on an
intermediate or result. Arithmetic applies to individual dimensions in
the suffix. The manual equivalent is `Fox.Spec.tensor ~prefix:"prefix" [Var "inputs"]`.

### Fox functions in interfaces

Use `val%fox` in an `.mli` or a module type to expose a `let%fox` binding.
Write the curried argument types, including labels. The exported value
keeps its Fox descriptor, so clients can use `Fox.jit`, `[@fox]`, and AD
just as they can inside the implementation. The [shared layers](lib/nn/fox_nn.mli)
and [losses](lib/loss/fox_loss.mli) use this convention. For example,
`Fox.jit Fox_nn.relu` compiles a layer directly, and
`Fox.jit (Fox.grad Fox_loss.mse)` computes gradients for both arguments.

```ocaml
(* model.mli *)
open Fox_core

type t [@@deriving fox]

val%fox run
  :  t
  -> x:(Value.t [@shape [batch; features]])
  -> (Value.t [@shape [batch]])

val%fox chunk
  :  size:(int [@static])
  -> (Value.t [@shape [n]])
  -> (Value.t [@shape [n / size; size]])
[@@requires size > 0 && n mod size = 0]
```

Here `type t [@@deriving fox]` exposes `fox_spec` and the two tree conversions
while keeping the record fields private. If both files declare the record
with `[@@deriving fox]`, the compiler also compares its field shapes.
See the [interface](test/signature_model.mli) and its
[implementation](test/signature_model.ml).

The label `size` names the static dimension in `chunk`. For a positional
parameter, write `(int [@static size])` in the interface. For a destructured
pair, use `((int * int) [@static? (rows, cols)])`.

The PPX generates a type alias such as `_fox_shape_run` on both sides.
Changing the result of `run` to `[batch; 1]` in only one file fails to build.
The [signature tests](ppx/test/signature_errors.mlt) show the compiler
diagnostics for this kind of mismatch.

- Tensor-only signatures allow consistent renaming of bound dimensions.
  Keep names identical when using records or custom specs, since their
  dimensions can be shared with other arguments.
- Arithmetic and `[@@requires]` are compared structurally, in order.
  Custom `[@fox.spec]` expressions are compared by syntax.
- This check compares declarations. Fox still checks actual tensor shapes,
  intermediate bindings and the body's result during evaluation or tracing.

### Without the PPX

If you build Fox functions by hand, `Fox.Fn.create` and
`Fox.Fn.signature` now use a record for each requirement.
Replace each pair `(lhs, rhs)` with ``{ lhs; relation = `Equal; rhs }``.
The PPX continues to accept existing equality expressions.

```ocaml
let norm_squared =
  Fox.Fn.create
    ~name:"norm_squared"
    ~input:(Fox.Spec.tensor [ Var "n" ])
    ~output:Fox.Spec.scalar
    (fun x -> Value.sum (Value.mul x x))
;;
```

The PPX supports top-level and local nonrecursive bindings and anonymous
functions with one or more dynamic arguments and explicit parameter and
result types. Arguments can be positional, labelled or optional. Multiple
arguments form a flat tuple in declaration order, preserving labels for
`Fox.jit_uncurried`, gradients and donation callbacks. The PPX resolves
`Value.t`, `Module.t` via `Module.fox_spec`, and tuples of any arity.
Use `[@fox.spec my_spec]` for a custom
type, including a legacy dictionary wrapped with
`Fox.Spec.tree (module My_treeable)`. See [the frontend tests](test/test_fn.ml)
for examples and [the inline expansions](ppx/test/test_deriving_fox.ml) for
the signature and implementation generated by `[@@deriving fox]`.

## Building

Fox uses [OxCaml](https://oxcaml.org/) 5.4.0+ox on Linux x86-64 and macOS arm64. The
[OpenXLA bindings](openxla) and Fox share a Dune workspace. Edit both in
one branch and Dune rebuilds the affected libraries together. Only the
[upstream XLA sources](openxla/vendor/openxla) are a Git submodule.

On macOS arm64, install Xcode and the Homebrew build prerequisites
(`brew install automake libffi pkgconf`) before creating the switch.

### Install Fox

From the Fox root, create a switch and install the two local packages.
This includes `fox`, `fox.core`, `fox.jit` and `fox.ppx`. The opam build
compiles the bindings. Running JIT programs also requires the
[native runtime](#openxla-runtime).

```bash
opam switch create . 5.4.0+ox \
  --repos fox-overlay=$PWD/opam-overlay,ox-b55228f98b66=git+https://github.com/oxcaml/opam-repository.git#b55228f98b66180813286ab3b6719436efb29529,default \
  --no-install
opam install --locked ./openxla/openxla.opam ./fox.opam
```

For [Async](async/README.md) and the multi-process launcher, install all
five packages with `opam install --locked . ./openxla`. The
[opam overlay](opam-overlay) supplies the optional [Torch backend](lib/torch/README.md).

In another Dune project using that switch, use the
[function API](#first-class-fox-functions). Add `fox.jit` to the libraries
for direct access to `Fox_jit`. The [standalone consumer](test/installed)
computes a gradient eagerly and through the JIT.

### OpenXLA runtime

The online helper initializes the XLA submodule and builds the adapter
from [the local C++ sources](openxla/native) on Linux x86-64 or macOS arm64.
It uses Git, Python 3.9+, curl and `patch` (plus Xcode on macOS). Bazel and its
pinned dependencies need network access and tens of GB of temporary space.
Adjust the job count for your machine.

```bash
tools/build-openxla --jobs 4
export OPENXLA_CI_INPUTS=1
export OPENXLA_LIBRARY="$PWD/openxla/ci-inputs/libopenxla.so"
```

The first variable tells Dune to reuse the built adapter for installation
and binding tests. The second lets programs load it from any directory.
After changing the native sources or XLA pin, rebuild the adapter and
restart processes that loaded it. The loader checks the ABI at startup.

For an [offline Dune build](openxla/docs/building.md#native-build), prepare
the dependencies once, unset `OPENXLA_CI_INPUTS` and build with Dune.
You can also pass `--prebuilt` to the online helper to try a
[verified CPU release](openxla/docs/building.md#pin-a-cpu-release-in-fox).
A missing or out-of-date pin, local native edits or an unsupported host
selects the source build. A failed download or integrity check stops it.

### Optional Torch backend and test suite

The full tests compare Fox with Torch. For GPU execution on Linux, follow the
[CUDA libtorch setup](lib/torch/README.md#cuda). For CPU execution, install
CPU libtorch before the test dependencies. Keep the unpacked directory in place because the
Torch bindings record its path at build time.

On Linux x86-64:

```bash
wget "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip" -O libtorch.zip
unzip -q libtorch.zip
export LIBTORCH=$PWD/libtorch
```

On macOS arm64, either unpack the macOS libtorch archive (which links Homebrew `libomp`,
`brew install libomp`):

```bash
curl -sSL "https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.7.1.zip" -o libtorch.zip
unzip -q libtorch.zip
export LIBTORCH=$PWD/libtorch
```

or install the self-contained PyTorch 2.7.1 wheel into an isolated `uv` environment
(which bundles `@rpath/libomp.dylib`):

```bash
uv venv --python 3.12 .venv-torch
uv pip install --python .venv-torch/bin/python torch==2.7.1
export LIBTORCH=$(.venv-torch/bin/python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
```

Then install the test dependencies and run the suite:

```bash
opam update fox-overlay
opam install --locked --deps-only --with-test . ./openxla
opam exec -- dune build @default @install @runtest @fmt
```

To use `fox.torch` outside the checkout after adding Torch, reinstall Fox
with `opam reinstall --locked . ./openxla`.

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

For repeated reads, allocate a host tensor once with
`let dst = Tensor.zeros_of_shape (Value.shape result)`. Each call to
`Fox_jit.blit_to_tensor result ~dst` waits for the result and fills that storage.
The shape and element type must match. Slices share the underlying storage, so
keep all aliases idle during the copy.

Dispatch waits for completion by default. With ``Fox.jit ~dispatch:`Async``
you can pass a pending result directly to the next call. Reading it on
the host or calling `Fox_jit.block_until_ready` waits and reports any
execution errors. Donation still invalidates the old owner at submission.
Host results and checks that need a device result still wait inside
the call. Keep the number of pending steps bounded, as in the
[GPT training loop](example/gpt/train.ml).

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

Follow the [CUDA build guide](openxla/docs/building.md#cuda) to prepare
and build the plugin. For a build from this workspace, set both paths
from the Fox root. Keep the CUDA preparation directory for runtime libraries.

```bash
ox="$PWD/openxla"
cuda_work="$HOME/.cache/ocaml-openxla/cuda-work"
export OPENXLA_LIBRARY="$PWD/_build/default/openxla/native/libopenxla.so"
export OPENXLA_GPU_PLUGIN="$PWD/_build/default/openxla/native/pjrt_c_api_gpu_plugin.so"
"$ox/tools/with-cuda" "$cuda_work" opam exec -- dune build @runtest-gpu --force
```

Use the same `tools/with-cuda` prefix to run an example if the toolkit and
cuDNN are outside the runtime search paths.

### Regenerating the lockfiles

Keep the OxCaml repository revision in sync with `.github/workflows/build.yml`.
The lockfile pins `oxcaml {= "latest"}`, which changes with each compiler release.

After changing dependencies (or bumping the pinned OxCaml repository commit and
recreating the switch without `--locked`), refresh the lockfiles at the root and in `openxla/`.
`ocamlformat` is installed explicitly so it lands in the lockfile for CI's
`@fmt` check; `--with-dev-setup` would also pull in `odoc` and `utop`, which the
OxCaml repository does not yet provide for 5.4.0+ox:

```bash
LIBTORCH=$PWD/libtorch opam install --deps-only --with-test . ./openxla
opam install ocamlformat
opam lock . ./openxla
```
