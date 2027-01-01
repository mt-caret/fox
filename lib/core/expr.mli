open! Core

module Var : sig
  type t =
    { name : string
    ; shape : Shape.t
    }
  [@@deriving compare, hash, sexp, fields ~getters]

  val type_id : t Type_equal.Id.t
  val dims : t -> int iarray

  include Comparable.S_plain with type t := t
end

module Atom : sig
  type 'v t =
    | Var of Var.t
    | Value of 'v
  [@@deriving sexp_of, compare, hash]

  val map : 'a t -> f:('a -> 'b) -> 'b t
  val shape : Value.t t -> Shape.t
  val dims : Value.t t -> int iarray
end

module Eq : sig
  type 'v t =
    { var : Var.t
    ; op : 'v Atom.t Op.t
    }
  [@@deriving sexp_of, compare, hash, fields ~getters]
end

(* Interleave each region immediately after [after] primitive equations. This preserves
   the existing primitive-only representation for optimizers while making the ordering of
   calls (including adjacent calls) explicit. The body type is different for an executable
   program and a transient linearization. *)
module Region : sig
  type ('a, 'body) t =
    { after : int
    ; operands : 'a Atom.t list
    ; results : Var.t Nonempty_list.t
    ; body : 'body
    }
  [@@deriving sexp_of, compare, hash]
end

type ('a, 'body) program = private
  { parameters : Var.t list
  ; consts : 'a Map.M(Var).t
  ; equations : 'a Eq.t list
  ; regions : ('a, 'body) Region.t list [@sexp.omit_nil]
  ; replay_blocks : int Map.M(Var).t
  ; return_vals : 'a Atom.t Nonempty_list.t
  ; out_tree_def : Value_tree.Def.t
  }
[@@deriving sexp_of, compare, hash, fields ~getters]

(* Child programs take their invariant captures as extra parameters after the arguments
   consumed by the region. Every value in a cache key is now structural. *)
type 'a body =
  | Scan of
      { steps : int
      ; reverse : bool
      ; carry : int
      ; items : int
      ; body : ('a, 'a body) program
      }
  | Cond of
      { inputs : int
      ; on_true : ('a, 'a body) program
      ; on_false : ('a, 'a body) program
      }
[@@deriving sexp_of, compare, hash]

type 'a t = ('a, 'a body) program [@@deriving sexp_of, compare, hash]

val create
  :  parameters:Var.t list
  -> consts:Value.t Var.Map.t
  -> equations:Value.t Eq.t list
  -> return_vals:Value.t Atom.t Nonempty_list.t
  -> out_tree_def:Value_tree.Def.t
  -> Value.t t

(** [create_program] is used by transformations that also record calls. *)
val create_program
  :  parameters:Var.t list
  -> consts:Value.t Var.Map.t
  -> equations:Value.t Eq.t list
  -> regions:(Value.t, 'body) Region.t list
  -> return_vals:Value.t Atom.t Nonempty_list.t
  -> out_tree_def:Value_tree.Def.t
  -> (Value.t, 'body) program

val without_regions_exn : ('a, 'body) program -> 'a t

val fold
  :  ('a, 'body) program
  -> direction:[ `Forward | `Reverse ]
  -> init:'acc
  -> primitive:('acc -> 'a Eq.t -> 'acc)
  -> region:('acc -> ('a, 'body) Region.t -> 'acc)
  -> 'acc

(** Group consecutive equations of a checkpoint's linear map or transpose, including the
    residuals they recompute. A forward block containing a replayable gather can also use
    an input barrier. Each contiguous run with the same label gets a fresh block number in
    evaluation order. Structural equality includes these boundaries. *)
val with_replay_blocks : ('a, 'b) program -> int Var.Map.t -> ('a, 'b) program

(** The variables that each block reads from outside. Blocks without any are omitted. *)
val replay_inputs : 'a t -> Var.Set.t Int.Map.t

(** Move captures to trailing parameters and return their arguments. *)
val lift_captures : ('a, 'b) program -> ('a, 'b) program * 'a list

val map : 'a t -> f:('a -> 'b) -> 'b t

(** Map only hoisted constants, leaving literal atoms in the graph unchanged. *)
val map_consts : 'a t -> f:('a -> 'a) -> 'a t

(** Like [map_consts], with the variable bound to each capture. *)
val mapi_consts : ('a, 'b) program -> f:(key:Var.t -> data:'a -> 'a) -> ('a, 'b) program

(** [Some value] replaces a hoisted constant with a literal of the same shape at every
    use, including direct returns. [None] keeps the constant as a parameter. *)
val inline_consts : 'a t -> f:('a -> 'a option) -> 'a t

val to_string_hum : ('a, 'body) program -> value_to_string:('a -> string) -> string
