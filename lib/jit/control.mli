(** Compile a single conditional or scan using the same lowering and capture semantics as
    the main JIT. *)

open! Core
open! Fox_core

module Make (_ : sig
    val parameter : Openxla.Builder.t -> index:int -> Shape.t -> Openxla.Op.t

    val prepare
      :  check_indices:bool
      -> Value.t Expr.t
      -> Value.t Expr.t * int Expr.Var.Map.t

    val snapshot
      :  ?client:Openxla.Client.t
      -> transfers:Runtime.Transfers.t
      -> Value.t list
      -> Value.t list

    val lower
      :  ?client:Openxla.Client.t
      -> print_hlo:bool
      -> Openxla.Builder.t
      -> Value.t Expr.t
      -> bounds:int Expr.Var.Map.t
      -> arguments:Openxla.Op.t list
      -> captures:Openxla.Op.t list
      -> Openxla.Op.t list * Openxla.Op.t option
  end) : sig
  val cond
    :  (module Treeable.S with type t = 'a)
    -> (module Treeable.S with type t = 'b)
    -> ?client:Openxla.Client.t
    -> ?print_hlo:bool
    -> ?check_indices:bool
    -> ?result:[ `Host | `Device ]
    -> ?transfers:Runtime.Transfers.t
    -> on_true:('a -> 'b)
    -> on_false:('a -> 'b)
    -> unit
    -> (predicate:Value.t -> 'a -> 'b) Staged.t

  val scan_pair
    :  (module Treeable.S with type t = 'a * Value.t)
    -> ?client:Openxla.Client.t
    -> ?print_hlo:bool
    -> ?check_indices:bool
    -> ?result:[ `Host | `Device ]
    -> ?transfers:Runtime.Transfers.t
    -> f:(carry:'a -> input:Value.t -> carry:'a * output:Value.t)
    -> unit
    -> (init:'a -> Value.t -> carry:'a * outputs:Value.t) Staged.t
end
