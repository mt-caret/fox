(** Compile a single conditional or scan using the same lowering and capture semantics as
    the main JIT. *)

open! Core
open! Fox_core

module Make (_ : sig
    val parameter : Openxla.Builder.t -> index:int -> Shape.t -> Openxla.Op.t

    val snapshot
      :  ?client:Openxla.Client.t
      -> transfers:Runtime.Transfers.t
      -> Value.t Expr.t
      -> Value.t Expr.t

    val lower
      :  Openxla.Builder.t
      -> Value.t Expr.t
      -> arguments:Openxla.Op.t list
      -> captures:Openxla.Op.t list
      -> Openxla.Op.t list * Openxla.Op.t option
  end) : sig
  val cond
    :  (module Treeable.S with type t = 'a)
    -> (module Treeable.S with type t = 'b)
    -> ?client:Openxla.Client.t
    -> ?print_hlo:bool
    -> ?result:[ `Host | `Device ]
    -> ?transfers:Runtime.Transfers.t
    -> on_true:('a -> 'b)
    -> on_false:('a -> 'b)
    -> unit
    -> (predicate:Value.t -> 'a -> 'b) Staged.t

  (** [scan state ~f ()] stages a loop over the leading axis of a tensor. Each iteration
      takes the current carry and one slice, returning a new carry and one output. The
      carry tree, shapes and types must be invariant. Returns the final carry and stacked
      outputs. The body is traced even for an empty leading axis. This is a standalone
      compiled loop. *)
  val scan
    :  (module Treeable.S with type t = 'a)
    -> ?client:Openxla.Client.t
    -> ?print_hlo:bool
    -> ?result:[ `Host | `Device ]
    -> ?transfers:Runtime.Transfers.t
    -> f:('a -> Value.t -> 'a * Value.t)
    -> unit
    -> (init:'a -> Value.t -> 'a * Value.t) Staged.t
end
