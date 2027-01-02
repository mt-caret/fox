# Data-parallel training

`Fox.pmap` compiles one Fox function for a group of devices. Each device
runs a copy of the same program, called a replica. Give every replica
the same initial model and optimizer state, then train on different
examples. The replicas exchange gradients before each optimizer update.

## One update on two devices

This model learns the mean of four numbers by minimizing squared error.
Each device sees two targets. The shape variable `batch` is 2. The outer
immutable array holds one **packed call** per device, in client order.
The number of replicas is separate from the tensor shape.

```ocaml
open! Core
open! Fox_core

let%fox step ~(weight : (Value.t[@shape []])) ~(targets : (Value.t[@shape [ batch ]]))
  : (Value.t[@shape []])
  =
  let%fox loss (weight : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let weight = Value.broadcast weight ~dims:(Value.dims targets) in
    let error = Value.sub weight targets in
    Value.mean (Value.mul error error)
  in
  let gradient = Fox.Parallel.pmean ((Fox.grad loss [@fox]) weight) in
  Value.sub weight (Value.mul (Value.of_float 0.25) gradient)
;;

let client = Openxla.Client.cpus ~count:2
let initial = Value.of_float 0.
let weights = Fox_jit.device_put_replicated (module Value) ~client initial
let run = Fox.pmap ~client ~donate:(fun (~weight, ~targets:_) -> [ weight ]) step
let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let updated =
  run
    [: (~weight:weights.:(0), ~targets:(vector [ 0.; 2. ]))
     ; (~weight:weights.:(1), ~targets:(vector [ 4.; 6. ]))
    :]
;;
```

The local gradients are −2 and −10. Both replicas apply the mean gradient
of −6 and return 1.5. Repeating the update yields 2.25 on both devices.
[The test](../../test/pmap/test_pmap.ml) also runs the same function with
`Fox.jit` on all four targets and checks the two trajectories.

To use two GPUs, build the [CUDA backend](../../README.md#device-values-and-cuda)
with NCCL and replace the client with
`Openxla.Client.gpus ~devices:[: 0; 1 :] ()`. To run these same tests on both
GPUs, set `FOX_TEST_MULTI_GPU=1` in the CUDA environment and run
`dune build @test/pmap/runtest --force`.

## Choosing what to reduce

This follows the [single-program model of JAX
`pmap`](https://docs.jax.dev/en/latest/_autosummary/jax.pmap.html).
Fox accepts explicit local inputs and returns explicit local outputs.
By default collectives use the entire replica group. Use a named mesh
to reduce or exchange values within smaller groups.

- For equal-sized batches with a mean loss, apply `Fox.Parallel.pmean` to
  each local gradient **before** clipping, momentum or AdamW. Averaging
  after those operations can give a different update. To report the
  global loss, average it separately.
- For gradient accumulation, sum the scaled gradients locally and
  communicate once per optimizer step. Use a different batch and random
  stream for each replica and microbatch.
- If masks give replicas different numbers of valid tokens, sum the
  local gradients of the **summed** losses with `Fox.Parallel.psum` and
  divide by the global valid count. Handle a zero count explicitly.
- All replicas participate in every collective in the same order. A
  replica can read its global number with `Fox.Parallel.axis_index ()`.
  `Fox.Parallel.axis_size ()` gives the global replica count as an OCaml
  integer at trace time, including replicas on other processes.

## Gathering and scattering rows

`Fox.Parallel.all_gather` stacks replica inputs along a new leading
axis. If replica 0 holds `[1; 2]` and replica 1 holds `[3; 4]`, each
receives `[[1; 2]; [3; 4]]`. A scalar input gives a vector.

`Fox.Parallel.psum_scatter` sums inputs with one row per replica, then
returns just the row for the current replica, removing the leading axis.
If the two inputs are `[2; 7]` and `[4; 9]`, the sum is `[6; 16]`.
Replica 0 receives 6 and replica 1 receives 16.

These operations are transposes of one another. The gradient of a
gather sums contributions from all replicas to each original row.
Both `psum` and `pmean` apply the same collective to incoming cotangents.
Outside `pmap`, the global size is one, so gathering inserts a singleton
axis and scattering removes it.

## Named meshes and tensor shards

A mesh gives each global replica one coordinate per named axis. In this
example the rows of the device grid are `[2; 3]` and `[0; 1]`. Moving
along `data` visits replicas 2 then 0, or 3 then 1. Moving along `model`
visits replicas 2 then 3, or 0 then 1.

```ocaml
let mesh =
  Fox.Mesh.create
    ~axes:[: "data", 2; "model", 2 :]
    ~devices:[: 2; 3; 0; 1 :]
;;

let weights = Tensor.indices [: 10; 20; 30 :]
let layout =
  Fox.Sharding.create
    mesh
    ~global:(Tensor.shape weights)
    ~axes:[: Some "model" :]
    ~padding:`Zero
;;

let mesh_client = Openxla.Client.cpus ~count:4
let shards =
  Fox_jit.device_put_sharded (module Value) ~client:mesh_client (fun ~replica ->
    Fox.Sharding.partition layout weights ~replica |> Value.of_tensor)
;;
```

Replicas 2 and 0 have model coordinate zero and receive `[10; 20]`.
Replicas 3 and 1 receive `[30; 0]`. The host callback uses global IDs,
and the resulting array stays in local client order. Keep the client
alongside the shards for execution. The same layout works across
processes when each process constructs only its own slices.

Splits must divide the corresponding global extent exactly unless you
request zero padding. `Fox.Sharding.slice layout ~replica` gives the
logical offsets and valid lengths. Exclude padding when counting items
or reducing over a sharded dimension. Unused mesh axes replicate the
shard. `Fox.Sharding.is_primary` chooses the copy at coordinate zero
along each of those axes.

## Collectives along one mesh axis

Use `Fox.Parallel.Group` with a static mesh axis in a `pmap` function.
On the mesh above, each value of `model` identifies a different shard.
Average over `data` to combine gradients of the same shard. Gather over
`model` to recover both shards.

```ocaml
let data = Fox.Mesh.axis mesh ~name:"data"
let model = Fox.Mesh.axis mesh ~name:"model"

let%fox average_and_collect (gradient : (Value.t[@shape [ n ]]))
  : (Value.t[@shape [ 2; n ]])
  =
  let open Fox.Parallel.Group in
  pmean ~axis:data gradient |> all_gather ~axis:model
;;
```

The mesh must cover the full client, including remote replicas. Keep the
same mesh and collective order on every worker. `Group.axis_index ~axis ()`
gives the rank within the group, even when the mesh uses a different
order from the global replica IDs. Reductions and their transposes follow
the same rules as the whole-world operations, within each group.

Use `Group.ppermute ~axis ~targets x` for point-to-point messages. For a
two-member group, `[: None; Some 0 :]` sends rank 1 to rank 0. Rank 1
receives zeros. Destinations must be unique. The reverse pass reverses
the sends.

`Group.all_to_all ~axis ~split_axis:0 ~concat_axis:1 x` splits each
replica's matrix evenly into blocks of rows. Each rank receives its own
block from every member and stacks the blocks side by side in sender
rank order. For a group of two, `[4; 3]` becomes `[2; 6]`. Swapping the
split and concatenation axes gives the inverse and the transpose.

## Running a sharded function

`Fox.shard_map` has the same local calling convention and donation rules
as `Fox.pmap`. Give it the mesh and a `Sharding.Tree` for each side of
the call to check local shapes, element types and group order before
launch. For `average_and_collect` above, a gradient of length 4 is
sharded along `model` and the gathered result is replicated.

```ocaml
let leaf ~dims ~axes =
  Fox.Sharding.create mesh ~global:{ Shape.dims; type_ = T Float } ~axes
  |> Fox.Sharding.Tree.leaf
;;

let input = leaf ~dims:[: 4 :] ~axes:[: Some "model" :]
let output = leaf ~dims:[: 2; 2 :] ~axes:[: None; None :]

let run =
  Fox.shard_map ~client:mesh_client ~mesh ~input ~output ~result:`Host average_and_collect
;;

let rows =
  run
    [: vector [ 2.; 4. ]; vector [ 6.; 8. ]
     ; vector [ 4.; 8. ]; vector [ 12.; 16. ]
    :]
;;
```

The function averages partial gradients from different data batches
and returns `[[3; 6]; [9; 12]]` everywhere. Fox checks each local tensor
but cannot tell whether it came from the right slice or check that copies
agree without further communication. For replicated inputs, supply
identical values along the unused mesh axes.

Use `Sharding.Tree.pair ~fst ~snd` for two packed arguments and
`Sharding.Tree.node` for records. The [two-axis training test](../../test/pmap/test_pmap.ml)
uses `Sharding.Tree.partition` to slice a global pair of host tensors, then
applies one update and donates only the weight shards.

## Replaying a parameter gather

Use `Fox_nn.gather_shards ~layout ()` to reconstruct a parameter inside
the block that needs it. The operation gathers along the split axes in
tensor order, merges the rank axes and trims padding. Its pullback
reduce-scatters in reverse order. The derivative of an unused padding
element is zero.

By default, `Fox.remat` retains needed collective outputs. A block using
`Fox_nn.gather_shards ~layout ~replay_in_remat:true ()` can keep the
local shard instead. This permits an extra gather during replay when
the reverse pass needs the full parameter. You can also opt in on an
individual `Fox.Parallel.Group.all_gather`. It does not make unrelated
collectives replayable.

With replay enabled, the forward block waits for its external inputs
before gathering the parameter, even in inference or a JVP. This prevents XLA from gathering every
layer at once when later layers depend on earlier activations. Existing
barriers from a nested derivative take precedence. See the
[fully sharded example](../../example/data_parallel/README.md#shard-the-parameters-and-the-moments)
for an eight-layer comparison, including a case where replay increases
peak live memory.

The policy and group ordering must be identical on every worker. Use
the same static block structure and call the same pullbacks in the same
order. Fox traces a fixed collective schedule for the replicas in a call.
Branching on process-local state while staging can leave workers waiting
for different collectives. The [two-axis replay test](../../test/training/test_gather_shards.ml)
shows both schedules and their gradients.

In a `Fox.Control.scan`, pass the local parameter stack as the scanned input
and put `Fox.remat` on the step. Keep the layer axis local and specify the
layout of one matrix when gathering it. The [two-layer test](../../test/training/test_scanned_shards.ml)
checks that the replay barrier waits for both the carry and the auxiliary
loss cotangents. The step count is static. Put collectives outside
`Fox.Control.cond` branches so ranks cannot choose different rendezvous.

## Tensor-parallel projections

Split the hidden dimension across a `model` axis. Each rank holds a
column slice of the first matrix and bias and the matching rows of the
second matrix. The input and final bias are replicated over `model`.
One sum produces the replicated output. No rank gathers the hidden
activations.

```ocaml
let%fox feed_forward
  ~(axis : (Mesh.Axis.t[@static]))
  ~(up : (Value.t[@shape [ width; local_hidden ]]))
  ~(up_bias : (Value.t[@shape [ local_hidden ]]))
  ~(down : (Value.t[@shape [ local_hidden; width ]]))
  ~(down_bias : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  x
  |> (Fox_nn.linear () [@fox]) ~weight:up ~bias:up_bias
  |> (Fox_nn.relu [@fox])
  |> (Fox_nn.row_parallel_linear ~axis () [@fox]) ~weight:down ~bias:down_bias
;;
```

Evaluate the same loss on every rank of a model group. Give each
independent data group the same number of examples. Differentiate
before applying `Optim.average_sharded_gradients`. The transpose of
the output sum adds one incoming gradient per model rank. The gradient
of each local weight therefore includes those copies of the loss.
A replicated leaf such as the final bias needs another sum across
its copies. Dividing both cases by the number of replicas gives the
gradient of the same mean loss as a single dense model.

The [projection test](../../test/pmap/test_tensor_parallel.ml) compares
the loss, both matrices, both biases and the input gradient on 1 × 4,
4 × 1 and 2 × 2 meshes. Floating-point reductions can round differently
when partitioned. For example, selecting a Float32 result for a Bfloat16
product keeps the partial sums in Float32 until after the collective.

## Expert-parallel dispatch

`Fox_nn.Expert_parallel` takes the global expert IDs chosen by your
router. Each group member owns a consecutive range of experts in axis
rank order. Use an equal number of experts per member. For instance,
with eight experts on two ranks, rank zero runs experts 0 through 3.

```ocaml
module E = Fox_nn.Expert_parallel

let%fox expert_layer
  (plan : (E.t[@static]))
  ~(indices : (Value.t[@shape [ batch; time; k ]]))
  ~(gates : (Value.t[@shape [ batch; time; k ]]))
  ~(experts : (Value.t[@shape [ local_experts; width; outputs ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : y:(Value.t[@shape [ batch; time; outputs ]]) * dropped:(Value.t[@shape []])
  =
  let ~blocks, ~slots, ~dropped = (E.dispatch plan [@fox]) ~indices x in
  let y =
    Value.matmul blocks experts
    |> (E.combine plan [@fox]) ~slots ~weights:gates
  in
  ~y, ~dropped
;;
```

Create the static plan with `E.create ~axis ~experts:8 ~capacity:32`.
Each source can send **up to 32 assignments to each expert**, including
repeated IDs. With two sources, `blocks` has shape `[4; 64; width]`.
An all-to-all exchanges fixed-size buffers. Empty rows are zero.
Keep each expert's computation independent across rows because padding
can occur in any source's segment. The inverse exchange restores source
order. The source applies the original gate weights to the returned
outputs.

A source that sends over its quota keeps the earliest assignments in
batch, time and choice order. Overflow contributes zero, including to
gradients. Surviving gates keep their original weights. Other sources'
unused slots stay empty. Monitor `dropped` on each source or sum it over
the expert axis. Choosing a capacity that covers the busiest source can
be expensive under severe imbalance. This implementation stably sorts
the expert IDs and their markers, inverts that permutation with a second
sort, and packs local rows before communicating. It uses neither a
token-by-expert routing matrix nor variable-size transfers.

The [expert tests](../../test/pmap/test_expert_parallel.ml) compare
softmax top-k routing against dense evaluation, including gradients of
the input, router logits and expert weights. They also cover duplicate
IDs, asymmetric routes and overload. The [distributed worker](../../test/distributed/worker.ml)
checks that gradients return to the correct source across processes.

## Clipping mixed gradients

If every replica contributes an equal-sized batch and all split parameters
use `Fox_nn.gather_shards`, call
`Optim.average_sharded_gradients ~layout` on the local gradient tree.
The gather pullback has already summed contributions on split axes.
This helper sums the remaining axes for each leaf, then divides by the
total replica count. For example, on a 2 × 2 mesh a sharded matrix may
need only the data-axis sum while a replicated bias needs both sums.

After combining independent examples, copies of a gradient shard must
agree along replicated axes. Pass the gradient layout to
`Optim.clip_shards_by_global_norm ~layout ~max_norm`, where `Optim` is
`Fox_optim.Make (Params)`. It computes one scaling factor for the whole
tree, including leaves that are fully replicated.

For example, split `[3; 0; 4]` into `[3; 0]` and `[4; padding]` along
`model`, with a second copy on `data`, and store bias gradient 12 on every
replica. The global norm is 13. A threshold of 6.5 halves every gradient.
The [clipping tests](../../test/training/test_clip_shards.ml) also cover
a fully empty shard and nonfinite values.

All replicas first exchange one scalar scale, the largest absolute value
after masking padding. Only a shard's primary contributes its normalized
sum of squares to the global sum. The output retains every copy and zeros
padded positions. No global gradient tensor is assembled.

## Placement and ownership

Each call uses one executable for all replicas. The input trees, element
types, shapes and donated positions must agree. The first call traces the
function. Subsequent calls with the same typed tree reuse the trace and
can select another executable if the donation layout changes.

Small host captures become constants. Larger captures are copied once
per local device and trace. Pass device values as inputs. Device placement
is checked before launch and a value on the wrong device raises. Use
`Fox_jit.device_put ~client ~device:i` for individual host tensors or
`Fox_jit.device_put_replicated` to copy a full host tree.

The example donates the old weights. Use `updated` as the next input
and release the final owners with `Iarray.iter updated ~f:Fox_jit.release`.
Keep the number of outstanding steps bounded with ``~dispatch:`Async``
and wait with `Fox_jit.block_until_ready` before timing or shutting down.

When all devices are local, Fox can prove index bounds from snapshots
of small host inputs or the range recorded at upload. If every shard
passes, the call needs no index synchronization. Other inputs share one
checked executable per donation pattern. Multiple processes always keep
the collective check when a bound depends on a runtime input. This keeps
workers on the same sequence of collectives.

An unproven bound uses a common error flag, so a bad index on one replica
makes the whole call fail. Each process reads one scalar and waits even
with asynchronous dispatch. A submitted replicated execution is never retried.

## Several updates in one call

A small step can finish on the GPU before the host has submitted its
successor. `Fox.pmap_scan` submits a sequence of steps as one XLA loop.
It carries state from one iteration to the next. Each replica reads the
next slice of its own input, performs any collectives and saves one
slice of the output.

```ocaml
let%fox advance ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
  : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
  =
  let next = Value.add carry (Fox.Parallel.pmean input) in
  ~carry:next, ~output:next
;;

let advance_all = Fox.pmap_scan ~client ~result:`Host advance

let results =
  advance_all
    [: (~init:(Value.of_float 5.), ~inputs:(vector [ 1.; 2.; 3. ]))
     ; (~init:(Value.of_float 5.), ~inputs:(vector [ 3.; 4.; 5. ]))
    :]
;;
```

Both replicas return a final `carry` of 14 and `outputs` of `[7; 10; 14]`.
The shape contracts describe a single iteration. With a tree of input
tensors, every leaf needs the same leading length. Output leaves gain
that axis. An empty sequence leaves the carry unchanged.

When only the final carry is needed, give the step an `output:unit`
field and return `~output:()`. The loop then allocates no tensor for
the per-step outputs. The caller receives `~outputs:()`.

This is a standalone call. Compile the step directly with
`Fox.pmap_scan`, outside any other trace. All workers must agree on the
number of iterations. Sequence length participates in the compilation
cache key. Larger groups reduce submission overhead, require storage for
all inputs and outputs, and postpone feedback. An index error anywhere
in the loop reaches every worker at the end of the call. Only the input
carry is eligible for donation.
