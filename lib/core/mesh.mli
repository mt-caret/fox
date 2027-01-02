open! Core
open! Ox_kernel

(** A rectangular array of global replica IDs. This layout is independent of the order in
    which a client accepts its local inputs. *)
type t [@@deriving equal]

module Axis : sig
  (** A named dimension of a particular mesh. Its identity includes the ordered partition,
      so differently ordered meshes cannot share a collective by accident. *)
  type t [@@deriving compare, equal, hash, sexp_of]

  val name : t -> string
  val size : t -> int
  val replicas : t -> int

  (** Each row fixes all other coordinates and lists global IDs in increasing order of
      this coordinate. *)
  val groups : t -> int iarray iarray

  (** Position of [replica] in its row of [groups]. *)
  val rank : t -> replica:int -> int
end

(** Axes have distinct nonempty names and positive sizes. [devices] lists a permutation of
    the global replica IDs starting at zero, in row-major order. Its length must equal the
    product of the axis sizes. *)
val create : axes:(string * int) iarray -> devices:int iarray -> t

val replicas : t -> int
val devices : t -> int iarray
val axes : t -> Axis.t iarray
val axis : t -> name:string -> Axis.t

(** Convert between global replica IDs and coordinates in [axes] order. *)
val coordinates : t -> replica:int -> int iarray

val replica : t -> coordinates:int iarray -> int
