# Bounded token prefetch

Build [a synchronous reader](../lib/data/README.md) once. Use
`Fox_async.Data.iter` from your training loop. In this example,
`apply` returns `unit Deferred.Or_error.t` after atomically applying
one microbatch. A checkpoint contains the model state and the next
microbatch index. With gradient accumulation, checkpoint at update
boundaries or include the uncommitted accumulation in your state.

```ocaml
open! Core
open! Ox
open! Async

let train ~data ~start ~until ~max_bytes ~stop ~apply ~save =
  let%bind result =
    Fox_async.Data.iter data ~start ~until ~max_bytes ~stop ~f:(fun batch ->
      let%map.Or_error () = apply batch.windows in
      `Continue)
  in
  let%bind.Or_error () = save ~next_step:result.next_step in
  return result.status
;;
```

Pass `start = 0` initially, then restore the saved cursor. `until`
is exclusive. Returning `` Ok `Stop `` from the callback commits its
batch. To stop before another callback, resolve `stop` instead. An
active callback finishes before the iterator closes the pipe, drops
unused reads and waits for its worker. Failed reads and failed callbacks
leave the cursor at the batch to retry. If an application partially
mutates state and then fails, roll it back before saving or restart from
a previous checkpoint.

Budget at least `Fox_data.batch_bytes data` bytes. Twice that size allows
reading one microbatch ahead while the callback runs. This bounds the
Int64 tensors in the pipeline, including the one being filled and the one
being used. It excludes the file mapping, allocator overhead, device
uploads and anything kept after the callback. Return from the callback
only when finished with the host batch. Prefetch immutable inputs here.
Updates to sparse weights still have to observe earlier updates to those
same rows.
