open! Core
open! Fox_core
module Dim = Dim
module Spec = Spec

module Fn : sig
  (** The curried views of a function and its two directional derivatives. [let%fox]
      generates all three from the same argument list. *)
  type ('a, 'b, 'call, 'jvp, 'vjp) calls =
    { curry : ('a -> 'b) -> 'call
    ; jvp : ('a -> tangents:'a -> 'b * 'b) -> 'jvp
    ; vjp : ('a -> cotangents:'b -> 'b * 'a) -> 'vjp
    }

  (** ['f] is the tupled function type. The other parameters describe the calls for the
      original result, the gradient and the value/gradient pair respectively. *)
  type ('f, 'calls, 'grad, 'both) descriptor

  type ('a, 'b, 'call) packed =
    ('a, 'b, 'call, 'a -> tangents:'a -> 'b * 'b, 'a -> cotangents:'b -> 'b * 'a) calls

  (** A custom call with a single packed input for subsequent transforms. *)
  type ('f, 'call) with_call =
    ( 'f
      , ('a, 'b, 'call) packed
      , ('a, 'a, 'a -> 'a) packed
      , ('a, Value.t * 'a, 'a -> Value.t * 'a) packed )
      descriptor
    constraint 'f = 'a -> 'b

  type 'f t = ('f, 'f) with_call constraint 'f = 'a -> 'b

  type signature =
    { name : string
    ; input : Spec.Schema.t
    ; output : Spec.Schema.t
    ; requires : (Dim.t * Dim.t) list
    }
  [@@deriving sexp_of]

  val create
    :  ?requires:(Dim.t * Dim.t) list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> ('a -> 'b)
    -> ('a -> 'b) t

  (** Used by [let%fox] to pack curried arguments and check intermediate shapes in the
      current call's dimension environment. *)
  type check_shape = Value.t Spec.t -> Value.t -> Value.t

  val create_with_calls
    :  ?requires:(Dim.t * Dim.t) list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> calls:(('a, 'b, _, _, _) calls as 'calls)
    -> grad:(('a, 'a, _, _, _) calls as 'grad)
    -> grad_and_value:(('a, Value.t * 'a, _, _, _) calls as 'both)
    -> (check_shape:check_shape -> 'a -> 'b)
    -> ('a -> 'b, 'calls, 'grad, 'both) descriptor

  val create_with_call
    :  ?requires:(Dim.t * Dim.t) list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> curry:(('a -> 'b) -> 'call)
    -> (check_shape:check_shape -> 'a -> 'b)
    -> ('a -> 'b, 'call) with_call

  (** Keep the checked function and its specs, using a single tupled argument even when
      accessed through [@fox]. *)
  val tupled : ('a -> 'b, _, _, _) descriptor -> ('a -> 'b) t

  (** The checked OCaml function used by [(f [@fox])]. *)
  val curried : ('a -> 'b, ('a, 'b, 'call, _, _) calls, _, _) descriptor -> 'call

  val input : ('a -> 'b, _, _, _) descriptor -> 'a Spec.t
  val output : ('a -> 'b, _, _, _) descriptor -> 'b Spec.t
  val signature : ('f, _, _, _) descriptor -> signature

  (** Check the contract in a fresh dimension environment and run the body under the
      caller's effect handler. *)
  val call : ('a -> 'b, _, _, _) descriptor -> 'a -> 'b

  val trace
    :  ('a -> 'b, _, _, _) descriptor
    -> in_tree_def:Value_tree.Def.t
    -> Value.t Expr.t
end

(** Checkpoint the function body during reverse-mode differentiation. See [Fox_core.remat]
    for recomputation and lifetime semantics. *)
val remat
  :  ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor
  -> ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor

(** Compile with the labels and currying of the declaration. By default each input tree,
    shape and element type is traced once. Contracts are checked during tracing. Pass
    [~retrace:true] to read changing captures on every call. As in [Fox_jit.jit], results
    stay on the device unless [~result:`Host] is requested. [donate] receives the packed
    input and consumes the selected device values, including aliases. *)
val jit
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ('a -> 'b, ('a, 'b, 'call, _, _) Fn.calls, _, _) Fn.descriptor
  -> 'call

(** Like [jit], taking one input in the same form as [Fn.call]. Multiple arguments form a
    tuple in declaration order, preserving labels. *)
val jit_uncurried
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ('a -> 'b, _, _, _) Fn.descriptor
  -> 'a
  -> 'b

(** The original arguments followed by [~tangents] with the input structure. *)
val jvp
  :  ('a -> 'b, ('a, 'b, _, 'jvp, _) Fn.calls, _, _) Fn.descriptor
  -> ('a * 'a -> 'b * 'b, 'jvp) Fn.with_call

(** The original arguments followed by [~cotangents] with the output structure. *)
val vjp
  :  ('a -> 'b, ('a, 'b, _, _, 'vjp) Fn.calls, _, _) Fn.descriptor
  -> ('a * 'b -> 'b * 'a, 'vjp) Fn.with_call

(** Keeps the arguments and labels of the original [let%fox] declaration. Returns the
    float scalar result and the gradient of every explicit input. To hold a value fixed,
    capture it in a local [let%fox] binding. *)
val grad_and_value
  :  ('a -> Value.t, _, 'grad, 'both) Fn.descriptor
  -> ('a -> Value.t * 'a, 'both, 'grad, 'both) Fn.descriptor

(** Like [grad_and_value], returning only the gradient with the input's structure. *)
val grad
  :  ('a -> Value.t, _, 'grad, 'both) Fn.descriptor
  -> ('a -> 'a, 'grad, 'grad, 'both) Fn.descriptor

(** Compile a data-dependent branch. Each branch receives the same arguments, with labels
    and currying preserved. The scalar Bool predicate is a runtime input. Both contracts
    are checked when tracing. Only the selected branch executes on the device. *)
val cond
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Fox_jit.Transfers.t
  -> on_true:('a -> 'b, ('a, 'b, 'call, _, _) Fn.calls, _, _) Fn.descriptor
  -> on_false:('a -> 'b, ('a, 'b, 'call, _, _) Fn.calls, _, _) Fn.descriptor
  -> unit
  -> predicate:Value.t
  -> 'call

(** [scan ~state step] compiles a loop over the first tensor axis. [step] takes the carry
    and one input slice. It returns the next carry and one output slice. The compiled
    function returns the final carry and all stacked outputs. Like [jit] and [cond], this
    runs at the outermost level. *)
val scan
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Fox_jit.Transfers.t
  -> state:'a Spec.t
  -> ('a * Value.t -> 'a * Value.t, _, _, _) Fn.descriptor
  -> init:'a
  -> Value.t
  -> 'a * Value.t
