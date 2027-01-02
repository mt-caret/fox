(** Fixed-capacity expert parallelism. Routing chooses global expert indices and weights
    separately. Tokens never move between independent groups on the mesh. *)

open! Core
open! Fox_core

type t

(** Every group member owns [experts / ranks] consecutive experts in group rank order.
    Reserve [capacity] slots per source rank per expert, shared across that source's
    batch. Both parameters must be positive and [experts] divisible by the axis size. *)
val create : axis:Mesh.Axis.t -> experts:int -> capacity:int -> t

(** Each choice sends one token to the indicated expert. Keep the first [capacity]
    assignments per source and expert in batch, time, choice order. Repeated expert IDs
    count separately. Later assignments are dropped, even if other sources leave spare
    slots. [dropped] is the local Int64 count before exchange.

    [blocks] has shape [local_experts, ranks * capacity, width]. Rows for each source rank
    are contiguous. Empty slots contain zeros. Apply a local row-wise expert computation,
    preserving the first two axes. Keep [slots] with the original source tokens for
    [combine]. *)
val%fox dispatch
  :  (t[@static])
  -> indices:(Value.t[@shape [ batch; time; k ]])
  -> (Value.t[@shape [ batch; time; width ]])
  -> blocks:(Value.t[@fox.spec block_spec t "width"])
     * slots:(Value.t[@shape [ batch; time; k ]])
     * dropped:(Value.t[@shape []])

(** Send expert outputs back to their sources, restore the original assignment order and
    sum with the supplied gate weights. Use the same plan and the [slots] returned by
    [dispatch]. Dropped assignments contribute zero to the result and gradients. The
    remaining weights are not renormalized. The expert outputs and weights must share a
    floating-point type. *)
val%fox combine
  :  (t[@static])
  -> slots:(Value.t[@shape [ batch; time; k ]])
  -> weights:(Value.t[@shape [ batch; time; k ]])
  -> (Value.t[@fox.spec block_spec t "outputs"])
  -> (Value.t[@shape [ batch; time; outputs ]])
