# Distributed CUDA workers

Build the [CUDA plugin with NCCL](building.md#cuda). If your prepared
CPU bundle predates the distributed runtime, rerun `python3 tools/prepare.py`
before building the adapter. A bindings-only installation needs a
matching external adapter and plugin.

Install the separate launcher with `opam install ./openxla_run.opam --locked`
in a source checkout. Its Core and Core_unix dependencies are optional for
applications using the bindings alone. Pass the worker command after `--`.
The launcher accepts `--devices 0,1` and `--devices=0,1` and leaves every
argument after the separator unchanged. Unknown, abbreviated or repeated
flags give a command-line error (exit 1). Invalid GPU assignments give
exit 2. A worker failure propagates its exit code, a signal gives exit 1
and a launcher timeout gives exit 124.

## One machine

Use the installed launcher to run a program on two visible GPUs.

```sh
tools/with-cuda "$cuda_work" openxla-run --devices 0,1 -- ./train.exe
```

By default, the launcher starts one process per selected device. Ordinals refer to
the current `CUDA_VISIBLE_DEVICES`. For example, with
`CUDA_VISIBLE_DEVICES=7,3`, `--devices 1,0` assigns GPU 3 to the first
worker and GPU 7 to the second. The selected device IDs must be distinct.
The launcher checks the **whole** inherited list before assigning devices.
[CUDA stops at the first invalid index](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices).
For example, with `CUDA_VISIBLE_DEVICES=0,-1,1`, GPU 1 is hidden. The launcher
rejects that list to keep GPU 1 hidden. Remove invalid, empty
or duplicate entries first, keeping only the devices you intend to use.

The launcher trims whitespace and normalizes decimal IDs. It accepts GPU
UUIDs and unique prefixes, plus [both MIG identifier formats](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/mig-device-names.html).
It checks syntax without querying the driver, so use valid device IDs and
avoid aliases that could identify the same GPU.

To run two processes with two GPUs each, group the devices in pairs.

```sh
tools/with-cuda "$cuda_work" openxla-run --devices 0,1,2,3 \
  --devices-per-process 2 --timeout-seconds 120 -- ./train.exe
```

In this example, process zero sees GPUs 0 and 1. Process one sees GPUs 2 and 3
as local devices 0 and 1. Every group must have the same size. The launcher
sets `CUDA_VISIBLE_DEVICES` and `OPENXLA_LOCAL_DEVICE_COUNT` on each worker.
Omit `~devices` when creating the client to use the whole group. An explicit
list must include every local ordinal in increasing order starting at zero.
In this example, both workers would pass `~devices:[: 0; 1 :]`. Choose the
physical GPU order with `openxla-run --devices`.

Process zero hosts XLA's coordinator on a loopback port selected at startup.
Use `--port 12345`
to choose a specific port. The launcher checks that the port is free
before starting any worker. It releases the port before process zero
binds it, so simultaneous launches can still race. Give concurrent jobs
distinct ports, including jobs started with other launchers.

```ocaml
open Openxla

let run train =
  let client = Client.distributed_gpus_from_env () in
  let rank = Client.process_index client in
  let result = train client ~rank in
  Client.shutdown client;
  result
```

Each worker compiles the same computation with
`Executable.compile_replicated` and submits one row of arguments per
**local** device. The number of rows is `Client.local_device_count client`.
`Client.device_count client` counts all devices. Ranks use the same
number of local GPUs. Ordered by rank and then local device index,
replicas receive distinct zero-based `Op.replica_id` values. All
replicas must execute the same collectives in the same order.
The [two-process test](../test/distributed_worker.ml) shows a global sum.

After the last successful step, call `Client.shutdown` on every worker.
It waits for pending work and for peers to finish. Calling it again has
no effect. An unhandled worker error should reach the launcher promptly.
The launcher stops and reaps the other workers and reports the failing
rank. Avoid waiting for a shutdown barrier while unwinding a failed
worker. To bound the entire job, pass `--timeout-seconds N` before `--`.
The launcher returns 124 on timeout. Each worker runs in its own process
group. If you use a shell wrapper, keep it alive until the job completes.
The launcher stops remaining processes in that group when the worker
exits and stops all worker groups on interruption or timeout. Children
that start new sessions need separate supervision.

## Several machines

Use a job supervisor to start one process per worker and terminate the
job if any worker fails. XLA's coordinator uses **unencrypted,
unauthenticated gRPC**. Use only on a trusted, isolated network. Set
these environment variables before starting each process.

| Variable | Value |
| --- | --- |
| `OPENXLA_COORDINATOR_ADDRESS` | The same reachable `host:port` on process zero for every worker |
| `OPENXLA_NUM_PROCESSES` | Number of workers |
| `OPENXLA_PROCESS_ID` | This worker's unique rank, starting at zero |

Set `CUDA_VISIBLE_DEVICES` so workers on the same machine own disjoint
GPUs. Each may control several GPUs, for example with
`Client.distributed_gpus_from_env ~devices:[: 0; 1 :] ()`.
Alternatively, supply the three settings explicitly to
`Client.distributed_gpus`. Both functions accept the usual allocator
settings and `~timeout_seconds` (default 120) for coordinator startup,
heartbeats and shutdown. XLA allows some additional time for errors to
propagate. This timeout does not cancel GPU kernels or stalled collectives.

## Verification

From the source checkout, set `cuda_work` to the CUDA preparation directory.
The following test uses two GPUs, one per process.

```sh
dune build --root . --profile cuda --build-dir _build-cuda @cuda
OPENXLA_TEST_DISTRIBUTED_GPU=1 \
OPENXLA_GPU_PLUGIN="$PWD/_build-cuda/default/native/pjrt_c_api_gpu_plugin.so" \
  tools/with-cuda "$cuda_work" dune build @test/runtest --force
```

XLA validates the GPU topology across workers. If the fingerprints
differ, compare the logged topology descriptions, including toolkit,
driver and clock speeds. Our two RTX 4090s reported different factory
clocks (2.52 and 2.58 GHz) with matching architecture and software.
For this specific case, we tested with
`XLA_PJRT_GPU_VALIDATE_TOPOLOGY=false` and
`XLA_FLAGS=--xla_gpu_shard_autotuning=false`. The first setting skips
the fingerprint check. The second lets each worker tune its own kernels
when the workers' tuning cache keys differ. Both are optional overrides.
Leave validation enabled on other machines.
