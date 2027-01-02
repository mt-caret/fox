# One training function, several devices

[train.ml](train.ml) fits `y = 3x − 2`. Each device receives four points in a
different part of the input range. The model and data stay on the device
for all 64 updates. Every step averages the local gradients across replicas
and donates the old weights. Every worker checks its final weights against
the same function trained on the entire batch on one CPU.

## Try it

From the Fox checkout, [build and install the matching OpenXLA
bindings](../../README.md#building). Start with two virtual CPU devices.

```bash
opam exec -- dune build example/data_parallel/train.exe
train=_build/default/example/data_parallel/train.exe
opam exec -- "$train"
```

For two GPUs, use the [CUDA environment](../../README.md#device-values-and-cuda)
with the NCCL-enabled plugin. Here `ox` is the matching ocaml-openxla checkout
and `cuda_work` is its CUDA preparation directory.

```bash
# One process drives both devices.
"$ox/tools/with-cuda" "$cuda_work" opam exec -- "$train" -cuda

# Two processes each drive one device.
opam install openxla_run
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1 --timeout-seconds 120 -- "$train" -distributed
```

Pass `-distributed` after the executable name. The examples reject a worker
launched without that flag so that all workers train the same model.

All three modes should report coefficients close to `(3 -2)` for both
`expected` and `actual`. Each mode uses the same shape contracts. For more
on the training step, see [how to use pmap](../../lib/jit/parallel.md).

## Share AdamW's moment buffers

[sharded.ml](sharded.ml) fits a vector to the mean of two targets. It trains
twice, comparing the weights and both AdamW moments against a replicated
reference. The default uses an odd number of weights on two virtual CPUs.

```bash
opam exec -- dune build example/data_parallel/sharded.exe
sharded=_build/default/example/data_parallel/sharded.exe
opam exec -- "$sharded"
"$ox/tools/with-cuda" "$cuda_work" opam exec -- "$sharded" -cuda -width 4194304
```

Each replica keeps all weights and one slice of each moment. For 4,194,304
Float32 weights, the three arrays use 48 MiB per replica with replication,
or 32 MiB with two-way sharding. The example reports the change in allocator
bytes on the first local GPU after upload and after training. Allocator rounding
can affect these numbers. Peak memory also depends on temporary buffers.

1. Use `Fox_jit.device_put_sharded` to upload each replica's initial state
   from `Adam.Sharded.of_state`.
2. Pass full local gradients to `Adam.Sharded.adamw`. It averages the gradients
   with reduce-scatter, clips by the global norm if requested, updates each
   slice and gathers the new weights. Skip the separate `pmean` on this path.
   The order of floating-point reductions can change the last bits.
3. To save a checkpoint, call `Adam.Sharded.gather ~client states` on all
   workers. Process zero receives a full host state that can be reloaded
   with a different replica count.

## Shard the parameters and the moments

[fsdp.ml](fsdp.ml) trains a stack of square linear layers with tanh activations
on an identity task. The CPU default uses a 2 × 2 mesh, a different batch per
replica, and nine rows per matrix. Two ranks split each matrix, padding the odd
row count. Two data groups hold independent copies of each shard. Every worker
compares its final weight and moment shards to slices of the replicated update.

```bash
opam exec -- dune build example/data_parallel/fsdp.exe
fsdp=_build/default/example/data_parallel/fsdp.exe
opam exec -- "$fsdp"
"$ox/tools/with-cuda" "$cuda_work" opam exec -- "$fsdp" -cuda
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1 --timeout-seconds 120 -- "$fsdp" -distributed
```

The GPU commands use two ranks in one parameter group. Four visible devices
can reproduce the CPU topology with `--devices 0,1,2,3`. In the fully sharded
modes each worker initializes only its own shards, including zero
padding. Each checkpointed block gathers one matrix. Its pullback
reduces and scatters that matrix's gradient.
[Average the remaining axes](../../lib/jit/parallel.md#clipping-mixed-gradients)
before global clipping. AdamW updates the local state and donates it to the
next call. The example compares two policies for the gathered matrix, holding
it for backward or permitting a second gather during replay.

The `scan` mode changes how the replay policy runs. It stacks the local
weights and both moment trees on the host, with shapes
`[layers, local_rows, width]`. One `Fox.Control.scan` step receives
`[local_rows, width]` and the current activation. Checkpointing that step
lets the reverse loop read its shard from the original stack, gather
a matrix again and reduce-scatter its gradient before writing to the
local gradient stack. Only the outer update donates the three stacks.
Every worker must use the same depth and sequence of collectives.

### Keep replicated weights with ZeRO-2

Use `-only zero2-scan` when each replica can keep the weights and you
want to shard gradients and AdamW moments. Each replica starts with
identical weights. [Mirrored_shards](mirrored_shards.mli) lets the
example keep the same layer and optimizer code.

1. Select the local parameter rows from the weight stack. Differentiate
   the loss with respect to these shards.
2. Pass each shard and its full matrix to the scanned block. `read` uses
   the full matrix in the forward pass and in checkpoint replay. Its
   tangent rule gathers the shard tangents. Fox transposes that rule
   into a reduce-scatter inside the reverse loop. Each block writes
   just its local gradient rows.
3. Average over the remaining data axis, clip, and apply AdamW locally.
   Gather the updated stack once so that the replicas stay identical.

The full matrix is a cache of the current shards. Always refresh it
after a change. The example checks the result against replicated AdamW
when you omit `-only`. Run `"$fsdp" -width 2 -layers 3 -fsdp-size 4`
on CPU to include two replicas with no logical parameter rows.

### Inspect the memory schedule

Run one mode per process with `-only` to skip the final host comparison.
These commands generate optimized HLO, allocation and live-range reports
for two mesh shapes on four virtual CPU devices.

```bash
out=$(mktemp -d)
for size in 2 4; do
  for mode in replicated retain replay scan zero2-scan; do
    dir="$out/$size-$mode"
    XLA_FLAGS="--xla_dump_to=$dir --xla_dump_hlo_as_text" opam exec -- \
      "$fsdp" -only "$mode" -fsdp-size "$size" -layers 8 -width 512 -batch 8 -steps 2
    grep -E 'all-gather.*\{\}:|reduce-scatter.*\{\}:|peak usage' "$dir"/*live-range.txt
    grep -c 'parameter .*maybe-live-out' "$dir"/*buffer-assignment.txt
    grep 'Total bytes:' "$dir"/*memory-usage-report.txt
  done
done
```

The pinned CPU compiler produced the following peak live bytes and assigned
bytes **per replica** for this Float32 step. Both figures come from XLA's
schedule, excluding process and allocator overhead. Different compilers and
devices can schedule the same graph differently.

| Shard group size | Mode | Peak live bytes | Assigned bytes |
| ---: | --- | ---: | ---: |
| 2 | replicated | 43,008,016 | 50,610,781 |
| 2 | retain | 21,135,417 | 25,313,789 |
| 2 | replay | 21,512,208 | 25,313,789 |
| 2 | scan | 25,182,224 | 26,231,145 |
| 2 | zero2-scan | 29,376,564 | 30,425,481 |
| 4 | replicated | 43,008,016 | 50,610,685 |
| 4 | retain | 14,843,925 | 15,073,569 |
| 4 | replay | 10,551,725 | 11,371,489 |
| 4 | scan | 12,599,312 | 13,123,849 |
| 4 | zero2-scan | 14,696,456 | 23,085,289 |

All 24 parameter and moment outputs share allocations with their donated
inputs. In four-way replay, the first full matrix gradient lives from
schedule positions 81 to 83. Its reduce-scatter finishes with that input
before the next matrix gradient appears at 95. Each of the eight full
gradients is reduced separately. The program gathers the weights eight
extra times and keeps at most one full weight live at once.

Two-way replay costs a little more peak memory in this example. The peak
occurs during optimization when several arrays of local shards remain live.
Saving gathered weights earlier does not reduce the space reserved by XLA.
Inspect both the schedule and communication cost on the intended system
before enabling replay.

Fully sharded `scan` produces two `while` loops. Each body has one matrix
all-gather. The reverse body also has one reduce-scatter. In the four-way run,
both loops carry `[8,128,512]` local shards and `[8,8,512]` activation
history. Neither carries `[8,512,512]` full weights or full gradients.
All three optimizer outputs reuse their input allocations. Scanning still
raises the peak here. At the optimizer step several complete stacks of
local shards overlap. Choose it to bound the traced graph as depth grows.

## Resume on a different mesh

`Fox_checkpoint.Sharded` stores one canonical copy of each nonempty
shard on a shared filesystem. Each worker only needs its own state.
Use a fresh directory per training step and make sure the filesystem
supports directory sync and atomic rename. The workers coordinate two
barriers, one after preparation and one after all writes. They use global
replica IDs, regardless of mesh ordering.

```ocaml
module Checkpoint = Fox_checkpoint.Sharded

let save ~path ~layout ~step ~seed ~coordinator ~barrier ~first states =
  let plan = Checkpoint.plan ~path ~layout ~step ~seed in
  if coordinator then Checkpoint.prepare plan;
  barrier ();
  Iarray.iteri states ~f:(fun local state ->
    Checkpoint.write plan (module State) ~replica:(first + local) state);
  barrier ();
  if coordinator then Checkpoint.publish plan
;;

let load ~path ~layout ~replica =
  Checkpoint.load_exn (module State) ~path ~layout ~replica
;;
```

Here `layout` describes the whole state tree, including AdamW's moments.
Use one consistent layout while saving. Replicated copies must already
agree. If a worker fails, abort the save on all workers and keep the
previous snapshot. Readers only see a usable snapshot after publication.

Pass the **new** layout to `load` to receive a host state for one replica,
the step and the seed. The field names, global dimensions and types must
match the original tree. The reader validates the source partition and
seeks to the rows that intersect the requested shard. It can restore a
large sharded parameter without allocating its full global tensor.

The [checkpoint tests](../../test/training/test_sharded_checkpoint.ml)
save from four virtual devices and restore two shards with new axis names,
sizes and padding. The pending and published manifests are S-expressions.
Each numeric data file is a single tensor in the existing checkpoint
format. Treat the directory as trusted, immutable training state. It
contains no checksums and loading one rank does not check other ranks'
data files.

In the four-way `zero2-scan` plan the reverse loop carries a full
`[8,512,512]` weight stack and a local `[8,128,512]` gradient stack.
Neither loop gathers parameters. The optimizer refreshes the replicas
with one all-gather outside the loops. This trades extra storage for
fewer parameter transfers. The assigned plan still includes temporary
storage during the update.

## Processes and replicas

Following the [multi-controller JAX model](https://docs.jax.dev/en/latest/multi_process.html),
each worker launches the same program and supplies **only its local
inputs**. Collectives reach every device, including those on other workers.
A worker with one local device passes a one-element immutable array to
`Fox.pmap`. Run collectives in the same order on all workers. Use the
same shapes, types, captures and donation settings.

`openxla-run` defaults to one worker per selected GPU. The device numbers
are relative to the launcher's `CUDA_VISIBLE_DEVICES`. To give two GPUs
to each of two workers, pass `--devices-per-process 2`.

```bash
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1,2,3 --devices-per-process 2 --timeout-seconds 120 -- \
  "$sharded" -distributed -width 17
```

The worker creates its client with `Openxla.Client.distributed_gpus_from_env ()`.
Both workers see local devices 0 and 1. The second worker supplies inputs for
global replicas 2 and 3. All four replicas train on distinct targets and
participate in every collective. Process zero compares the final weights and
both moments against the replicated run. Each process
calls `Openxla.Client.shutdown` after its final successful step. The launcher
stops the other workers if one fails.

For a separate job supervisor, set `OPENXLA_COORDINATOR_ADDRESS`,
`OPENXLA_NUM_PROCESSES` and `OPENXLA_PROCESS_ID` as described in the
[OpenXLA guide](https://github.com/mt-caret/ocaml-openxla/blob/f318eb402437eb4f78b64940494311d244953ad8/docs/distributed.md).
Use a trusted, isolated network. The coordinator is unauthenticated and
the traffic is unencrypted. The local launcher uses loopback.

## Checks for two GPUs

Under the CUDA environment, the following runs the training examples and
checks one worker driving both GPUs and two workers driving one GPU each.
An invalid index on the final replica reaches the entire group. Both GPUs
can participate in another collective after handling the error.

```bash
FOX_TEST_MULTI_GPU=1 "$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  dune build @runtest-multi-gpu @test/distributed/runtest @test/pmap/runtest --force
```
