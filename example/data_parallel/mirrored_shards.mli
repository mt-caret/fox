(** Replicated parameters and sharded gradients for the ZeRO-2 example. *)
open! Core

open! Ox
open! Fox_core

(** Select this replica's shard, padding missing coordinates with zeros. *)
val%fox local
  :  layout:(Sharding.t[@static])
  -> (Value.t[@fox.spec global_spec layout])
  -> (Value.t[@fox.spec local_spec layout])

(** [cached] must equal [Fox_nn.gather_shards] of [shard] on all replicas. This is a read
    of one parameter with a redundant cache. Pass [shard] as the differentiable variable
    and refresh [cached] after every update. The primal reads [cached] without
    communication. The tangent gathers the shards, so the transpose reduce-scatters the
    gradient to [shard]. The derivative treats [cached] as a constant. *)
val%fox read
  :  layout:(Sharding.t[@static])
  -> cached:(Value.t[@fox.spec global_spec layout])
  -> shard:(Value.t[@fox.spec local_spec layout])
  -> (Value.t[@fox.spec global_spec layout])
