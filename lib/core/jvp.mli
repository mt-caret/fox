open! Core

module Dual_number : sig
  (* XCR mtakeda: Does this type need to be exposed? Could we e.g. make it abstract with
     creation functions / private? user: good call - made it abstract. The only consumer
     (the [jvp] transform) reads [primal]/[tangent] and calls [to_value], so those
     accessors are all we expose; the internal [id] tag (and the representation) are now
     hidden. No external code constructs a [Dual_number] directly - they come from
     [dual_number] / [lift] - so no creation function is needed here either. *)

  (** A primal value paired with its tangent (absent for non-differentiable values).
      Carried through a computation as a [Value.t] - see [to_value]. *)
  type t

  val primal : t -> Value.t
  val tangent : t -> Value.t option
  val to_value : t -> Value.t
end

(** The forward-mode (JVP) tracer. Under [handle], each [Op] effect is interpreted on
    [Dual_number]s, propagating tangents alongside primals. *)
type t

type regions =
  { scan : t -> Control_flow.Scan.t -> Control_flow.Scan.result
  ; cond : t -> Control_flow.Cond.t -> Value.t list
  }

val create : mode:[ `Forward | `Reverse of regions | `Linearize of regions ] -> t
val zero_tangent : Shape.t -> Value.t

(** Build the zero from a scalar when running under an operation handler. *)
val broadcast_zero : Shape.t -> Value.t

val dual_number : t -> primal:Value.t -> tangent:Value.t option -> Dual_number.t

(** Views an arbitrary [Value.t] as a [Dual_number]: a value already tagged by this tracer
    keeps its tangent, anything else gets a zero (or absent, for non-float) tangent. *)
val lift : t -> Value.t -> Dual_number.t

val differentiable : Value.t -> bool

(** Explicit branch and sequence inputs carry directions only for active leaves. *)
val split_inputs
  :  t
  -> Value.t list
  -> primals:Value.t list * tangents:Value.t list * active:bool list

val unpack_inputs : t -> active:bool list -> Value.t list -> Value.t list

(** Carries and region outputs keep a slot for every floating leaf. *)
val pack : t -> Value.t list -> Value.t list

val activity : t -> Value.t list -> bool list

val scan_activity
  :  t
  -> steps:int
  -> init:Value.t list
  -> outputs:bool list
  -> carry:bool list * outputs:bool list

val unpack_results : t -> active:bool list -> Value.t list -> Value.t list
val handle : t -> f:(unit -> 'a) -> 'a
