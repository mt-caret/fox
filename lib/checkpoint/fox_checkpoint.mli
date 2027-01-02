(** Binary snapshots of parameter or optimizer trees. The format stores named tree
    structure, dimensions, element types and row-major tensor data, plus a completed step
    count and a seed for deriving fresh random keys. *)

open! Core
open! Ox_kernel
open! Fox_core

(** Download device leaves on demand without consuming them. Sync the file before
    atomically replacing [path]. Replacements keep the previous file's access permissions.
    New files use [0o666] subject to the process umask. Sync the parent directory after
    rename. If this last sync fails, the new checkpoint is already visible. *)
val save
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> step:int
  -> seed:int
  -> 'a
  -> unit

(** [load (module State) ~path ~like] returns [(~step, ~seed, ~state)] with fresh CPU
    tensors. [like] supplies the expected structure and shapes. Its contents are not read.
    Errors include [path] and identify incompatible, truncated or overlong files. *)
val load
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> like:'a
  -> (step:int * seed:int * state:'a) Or_error.t

(** As [load], with an expected tree definition instead of a populated template. For
    instance, pass [out_tree_def] from tracing the state initializer. Use a trusted
    definition that describes the tree returned by the supplied module. The file's field
    names, dimensions and element types are checked before allocating payload tensors. An
    error is also returned if decoding changes the tree definition. *)
val load_from_def
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> def:Value_tree.Def.t
  -> (step:int * seed:int * state:'a) Or_error.t

(** Like [load], raising on error. *)
val load_exn
  :  (module Treeable.S with type t = 'a)
  -> path:string
  -> like:'a
  -> step:int * seed:int * state:'a

(** Reshardable snapshots in a shared directory. Worker processes coordinate the barriers
    themselves. Each has the same global tree of layouts and the same step and seed. Use a
    fresh directory on a trusted filesystem with atomic same-directory rename. *)
module Sharded : sig
  type t

  (** Build a plan locally on each worker. Each leaf's layout belongs to one common mesh.
      The plan describes a single immutable snapshot. *)
  val plan : path:string -> layout:Sharding.Tree.t -> step:int -> seed:int -> t

  (** One coordinator creates the directory exclusively and writes a pending manifest.
      Other workers must wait for this call to return before [write]. *)
  val prepare : t -> unit

  (** Call once for each global replica ID, including replicas with no primary shards.
      [state] supplies that replica's local tensors. Only primary copies are downloaded
      and stored. Padding is omitted. All copies of a replicated shard should agree. Keep
      the state unchanged until this returns. *)
  val write : t -> (module Treeable.S with type t = 'a) -> replica:int -> 'a -> unit

  (** After all writers return, one coordinator checks every completion marker, syncs the
      directory entries and atomically publishes the manifest. A failure before
      publication leaves the directory unreadable by [load]. Retry an interrupted save in
      a fresh directory. *)
  val publish : t -> unit

  (** Load one replica onto the host. [layout] gives the new partition. Field names,
      global shapes and element types must match. The reconstructed state must contain
      every field of [layout]. The mesh, axes and replica count can all change. Reads only
      overlapping data and zeroes any new padding. *)
  val load
    :  (module Treeable.S with type t = 'a)
    -> path:string
    -> layout:Sharding.Tree.t
    -> replica:int
    -> (step:int * seed:int * state:'a) Or_error.t

  (** Like [load], raising on error. *)
  val load_exn
    :  (module Treeable.S with type t = 'a)
    -> path:string
    -> layout:Sharding.Tree.t
    -> replica:int
    -> step:int * seed:int * state:'a
end
