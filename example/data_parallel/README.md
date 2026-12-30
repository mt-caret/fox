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
"$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  openxla-run --devices 0,1 --timeout-seconds 120 -- "$train" -distributed
```

All three modes should report coefficients close to `(3 -2)` for both
`expected` and `actual`. Each mode uses the same shape contracts. For more
on the training step, see [how to use pmap](../../lib/jit/parallel.md).

## Processes and replicas

Following the [multi-controller JAX model](https://docs.jax.dev/en/latest/multi_process.html),
each worker launches the same program and supplies **only its local
inputs**. Collectives reach every device, including those on other workers.
A worker with one local device passes a one-element immutable array to
`Fox.pmap`. Run collectives in the same order on all workers. Use the
same shapes, types, captures and donation settings.

`openxla-run` starts one worker per selected GPU. The device numbers
are relative to the launcher's `CUDA_VISIBLE_DEVICES`. Each worker sees
just its assigned GPU as device zero. The worker creates its client with
`Openxla.Client.distributed_gpus_from_env ~devices:[: 0 :] ()`. Each process
calls `Openxla.Client.shutdown` after its final successful step. The launcher
stops the other workers if one fails.

For a separate job supervisor, set `OPENXLA_COORDINATOR_ADDRESS`,
`OPENXLA_NUM_PROCESSES` and `OPENXLA_PROCESS_ID` as described in the
[OpenXLA guide](https://github.com/mt-caret/ocaml-openxla/blob/2479ee6f5d9fb675f347b965a247d9e1fe93fd8a/docs/distributed.md).
Use a trusted, isolated network. The coordinator is unauthenticated and
the traffic is unencrypted. The local launcher uses loopback.

## Checks for two GPUs

Under the CUDA environment, the following runs both training modes and
checks that one invalid index reaches both workers. Both can issue a new
collective after handling the error.

```bash
FOX_TEST_MULTI_GPU=1 "$ox/tools/with-cuda" "$cuda_work" opam exec -- \
  dune build @runtest-multi-gpu @test/distributed/runtest @test/pmap/runtest --force
```
