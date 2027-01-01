# Waiting for device work from Async

Install the bindings and their optional Async companion from one revision.
In a source checkout, run `opam install --locked ./openxla.opam ./openxla_async.opam`.
The opam installation expects a [matching native adapter](building.md).
Add `openxla.async` to the application's Dune libraries. Dune installs that
name as a redirect to the separate `openxla_async` library.

```ocaml
open! Core
open! Ox
open! Async
open Openxla

let read_loss_exn (loss @ local unique) =
  let pending = Openxla_async.to_bigarray_exn (borrow_ loss) ~kind:Bigarray.float32 in
  Buffer.release loss;
  let%map data = pending in
  Bigarray.Genarray.get data [||]
;;
```

The read retains an independent owner before returning. In this example the
caller transfers a unique scalar to `read_loss_exn` and the read survives that
handle's immediate release. An overlapping donation may have to copy the input.
A completed transfer returns fresh host storage. Dropping the deferred leaves
the job running and its owner is released when the job finishes.

Use `ready` to check producer status without moving data. `to_bigarray` also
checks the element type. Use `to_bf16_bits` for raw Bfloat16 data. Each returns
a deferred `Or_error.t`. The corresponding `_exn` function raises on failure in
the caller's monitor. `compile` takes an already built computation and runs
`Executable.compile` on a worker.

## Scheduling

Submit from the Async scheduler. Up to four waits or reads and one compilation
can run at a time. The bound applies to workers. Use a bounded producer or wait
for prior results before queuing more work to limit pending owners. Normal Async
shutdown rejects new submissions and drains outstanding work, subject to the
application's force deadline. Check results explicitly to observe failures.

Keep submitting dependent device work directly with
`Executable.run_donating_async`. PJRT can apply backpressure to submissions.
The Async wrappers move waits, downloads and compilation off the scheduler.
They do not cover graph construction, input validation or execution dispatch.
No application scheduler is needed for `openxla-run` or for the base bindings.
