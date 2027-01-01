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

(** True on exactly one replica of each shard, chosen by taking coordinate zero on every
    unused mesh axis. Useful when saving only one copy. *)
val is_primary : t -> replica:int -> bool

(** Slice a global host tensor and zero-pad to [local_shape]. The result may share the
    original storage. [replica] is a global replica ID. *)
val partition : t -> replica:int -> Tensor.t -> Tensor.t
