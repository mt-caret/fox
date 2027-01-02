# Using Fox with Async

For streaming training batches, see [bounded token prefetch](data.md). The reader
tracks the next uncommitted batch so a checkpoint can resume without skipping
prefetched data.

Install `fox_async` alongside the matching Fox package and [OpenXLA runtime](../README.md#openxla-runtime).

```sh
opam install ./fox.opam ./fox_async.opam --locked
```

Link `fox.async` alongside `async`, `core`, `fox.core` and `fox.jit`. A logger can schedule a
copy of a scalar loss and release its own reference immediately.

```ocaml
open! Core
open! Ox
open! Async
open! Fox_core

let log_loss loss =
  let copy = Fox_async.to_tensor loss in
  Fox_jit.release loss;
  let open Deferred.Or_error.Let_syntax in
  let%map tensor = copy in
  print_s [%sexp (tensor : Tensor.t)]
;;
```

Use `Fox_async.ready` to wait without a copy. Both calls return a
`Deferred.Or_error.t`. The `_exn` variants raise on error. Submit from the
scheduler and limit outstanding work, for example by awaiting the previous
log before starting the next one. The workers are bounded. A queued request
retains its input even when the consumer drops its deferred.

A later donation can still invalidate your handle. The queued read keeps
the original data alive, which can prevent reuse of that allocation.
Use ``~dispatch:`Async`` for device submission when appropriate. Tracing, cold
compilation and index checks can still block the thread calling the JIT.

## Saving training state

`Fox_async.Checkpoint.save (module State) ~path ~step ~seed state` takes
a snapshot before returning. You can donate the old device weights on the
next step. A pending save can keep those allocations live until the writer
finishes. Host arrays are copied synchronously, so keep large mutable host
tables out of this path.

The worker downloads one leaf at a time and uses the existing
`Fox_checkpoint` format, file sync and atomic rename. Only one asynchronous
save may be in flight. Await it and handle the result before submitting
another. Normal shutdown drains an outstanding save, even when the caller
drops the deferred. Use `Fox_checkpoint.load` to restore.
