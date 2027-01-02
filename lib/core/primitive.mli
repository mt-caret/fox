(** Pure, single-result tensor operations. Register no global state. A declaration owns
    its shape rule and the implementations known when the declaration is created. *)

open! Core

(** Static parameters form part of the JIT cache key. Use immutable values and include
    every option that can affect a result in both [compare] and [hash]. *)
module type Static = sig
  type t [@@deriving compare, hash, sexp_of]
end

(** Each backend owns a typed key. The key determines the type of its implementation. An
    implementation must be a pure function of its static parameters and operands. In
    particular it must not mutate inputs, close over tensors, communicate between replicas
    or rely on hidden random state. Checkpointing may replay it. *)
type 'p implementation =
  | Implements : 'backend Type_equal.Id.t * ('p -> 'backend) -> 'p implementation

type 'p declaration

(** A declaration applied to its static parameters. Dynamic operands live separately in
    [Op.Custom] so that every Fox transformation can visit them. *)
type t [@@deriving compare, equal, hash, sexp_of]

(** Declare once outside tracing. Distinct declarations have distinct in-process
    identities even if they share a name. Names are for diagnostics. Duplicate backend
    keys raise. The shape rule must validate operand count, element types and dimensions.
    Mark expensive products with [~cost:`Product] to save their results under
    [Fox.remat ~policy:`Save_products]. Use [`Shared_product] if the pullback reconstructs
    the forward call to reuse its saved results. In this case the pullback must also see
    the same operand identities, without a replay barrier. The default cost is [`Cheap]. *)
val declare
  :  ?cost:[ `Cheap | `Product | `Shared_product ]
  -> name:string
  -> (module Static with type t = 'p)
  -> infer:('p -> Shape.t iarray -> Shape.t Or_error.t)
  -> 'p implementation iarray
  -> 'p declaration

val apply : 'p declaration -> 'p -> t

(** [matches declaration op] recovers [op]'s typed parameters only if it was created from
    this exact declaration. *)
val matches : 'p declaration -> t -> 'p option

val name : t -> string
val cost : t -> [ `Cheap | `Product | `Shared_product ]
val infer : t -> Shape.t iarray -> Shape.t Or_error.t
val find : t -> backend:'backend Type_equal.Id.t -> 'backend option
val find_exn : t -> backend:'backend Type_equal.Id.t -> 'backend
