(** Bounded prefetch of immutable [Fox_data] inputs. *)

open! Core
open! Ox
open! Async

type completion = private
  { next_step : int
  ; peak_bytes : int
  ; status : [ `Finished | `Stopped ] Or_error.t
  }
[@@deriving sexp_of]

(** [iter data ~start ~until ~max_bytes ~f] calls [f] serially for each microbatch from
    [start] up to but excluding [until]. One worker at a time reads ahead off the
    scheduler.

    [max_bytes] bounds the total Int64 payload reserved for an active read, queued batches
    and the current call to [f]. It must fit at least one local batch. [peak_bytes]
    reports the maximum reserved. This excludes file mappings, heap overhead and anything
    retained by the caller after [f] resolves.

    [Ok `Continue] and [Ok `Stop] commit the whole batch. An error or exception in [f]
    leaves its batch uncommitted. [next_step] always points to the first uncommitted
    batch, including on errors. Save it with the corresponding model state. The caller is
    responsible for keeping those updates atomic.

    [Ok `Stop] explicitly requests [`Stopped]. A determined [stop] prevents another call
    to [f]. If the range is already complete, including an empty range or a final
    [Ok `Continue], the signal leaves the status [`Finished]. [iter] lets an active
    callback finish, discards unused reads and joins the worker before returning. Errors
    from unused read-ahead are ignored. Keep mutable state such as sparse weights outside
    the reader. *)
val iter
  :  ?stop:unit Deferred.t
  -> Fox_data.t
  -> start:int
  -> until:int
  -> max_bytes:int
  -> f:(Fox_data.batch -> [ `Continue | `Stop ] Deferred.Or_error.t)
  -> completion Deferred.t
