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
[OpenXLA guide](https://github.com/mt-caret/ocaml-openxla/blob/422cec538ceac10ef24d103e19d5098231898bb3/docs/distributed.md).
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
