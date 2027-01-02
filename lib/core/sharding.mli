open! Core
open! Ox_kernel

(** A tensor's logical global shape and its placement on a mesh. *)
type t

(** [axes] has one entry per tensor dimension. [Some name] splits it over the named mesh
    axis. Each name may appear at most once. An unused mesh axis replicates every shard.
    By default each split must be exact. [~padding:`Zero] explicitly allows padding at the
    end of split dimensions. *)
val create
  :  ?padding:[ `Exact | `Zero ]
  -> Mesh.t
  -> global:Shape.t
  -> axes:string option iarray
  -> t

val mesh : t -> Mesh.t
val axes : t -> Mesh.Axis.t option iarray
val global : t -> Shape.t
val padded : t -> Shape.t
val local_shape : t -> Shape.t

type slice =
  { offsets : int iarray
  ; lengths : int iarray
  }
[@@deriving sexp_of]

(** The logical part of the local tensor, in global coordinates. [lengths] excludes
    padding. The padding of a fully empty shard starts at [global] extent. *)
val slice : t -> replica:int -> slice

(** Mesh axes unused by this layout, in mesh order. *)
val replicated_axes : t -> Mesh.Axis.t iarray

(** True on exactly one replica of each shard, chosen by taking coordinate zero on every
    unused mesh axis. Useful when saving only one copy. *)
val is_primary : t -> replica:int -> bool

(** Slice a global host tensor and zero-pad to [local_shape]. The result may share the
    original storage. [replica] is a global replica ID. *)
val partition : t -> replica:int -> Tensor.t -> Tensor.t

(** A tree with one layout per tensor in a packed Fox input, output or model state. Node
    names and the order of leaves agree with [Value_tree]. *)
module Tree : sig
  type layout = t
  type t

  val leaf : layout -> t
  val node : (string * t) list -> t

  (** Pair nodes are used for packed arguments and tuple fields, including labelled ones.
      Larger tuples nest to the right. *)
  val pair : fst:t -> snd:t -> t

  (** Paths start at the root. Siblings are visited in name order. *)
  val leaves : t -> (path:string list * layout:layout) list

  val global_def : t -> Value_tree.Def.t
  val local_def : t -> Value_tree.Def.t
  val check_mesh : t -> mesh:Mesh.t -> unit
  val check_local : t -> Value_tree.Def.t -> unit

  (** Partition every host leaf according to its layout. Supply a global replica ID, for
      example from [Fox_jit.device_put_sharded]. Accessing device values here downloads
      them. A worker can instead build each local tensor directly using [slice]. *)
  val partition : t -> replica:int -> Value_tree.t -> Value_tree.t
end
