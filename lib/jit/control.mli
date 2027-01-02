(** Compile a single conditional or scan using the same lowering and capture semantics as
    the main JIT. *)

open! Core
open! Fox_core

type branch =
  { builder : Openxla.Builder.t
  ; operands : Openxla.Op.t list
  ; outputs : Openxla.Op.t list
  ; valid : Device_check.t option
  }

val conditional
  :  predicate:Openxla.Op.t
  -> on_true:branch
  -> on_false:branch
  -> outputs:Openxla.Op.t list * valid:Device_check.t option

module Make (_ : sig
    type bounds

    val unchecked : bounds
    val parameter : Openxla.Builder.t -> index:int -> Shape.t -> Openxla.Op.t
    val prepare : check_indices:bool -> Value.t Expr.t -> Value.t Expr.t * bounds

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
      -> bounds:bounds
      -> arguments:Openxla.Op.t list
      -> captures:Openxla.Op.t list
      -> Openxla.Op.t list * Device_check.t option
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
