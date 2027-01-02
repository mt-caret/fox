open! Core
open! Effect
open! Effect.Deep

type _ Effect.t += Op : Value0.t Op.t -> Value0.t t

(** Runs [f], interpreting each [Op] effect it performs with [handle]. If [handle] raises,
    the exception is raised at the operation's call site in [f]. *)
val handle : f:(unit -> 'a) -> handle:(Value0.t Op.t -> Value0.t) -> 'a

module Private : sig
  (** Supply [pmap]'s static global replica count while tracing [f]. Outside
      [with_axis_size] the count is one. *)
  val with_axis_size : replicas:int -> f:(unit -> 'a) -> 'a

  val axis_size : unit -> int

  (** Attach a linearization to a composite unary function. Ordinary handlers evaluate
      [primal] with their usual primitive operations. [tangent] receives both the original
      input and the computed primal. It must be linear in the input tangent so the
      existing transpose rules can compute the pullback. To support checkpoint replay,
      keep tensor inputs explicit and avoid collectives in these private rules. *)
  val custom_jvp
    :  primal:(Value0.t -> Value0.t)
    -> tangent:(input:Value0.t -> primal:Value0.t -> Value0.t -> Value0.t)
    -> Value0.t
    -> Value0.t

  module Unary_rule : sig
    (** [Stop] removes the active direction. A [Pushforward] returning a numerical zero
        still carries a direction through subsequent operations. *)
    type tangent =
      | Stop
      | Pushforward of (input:Value0.t -> primal:Value0.t -> Value0.t -> Value0.t)

    type t =
      { primal : Value0.t -> Value0.t
      ; tangent : tangent
      }
  end

  val apply_unary : Unary_rule.t -> Value0.t -> Value0.t

  (** Ask an enclosing transformation to apply a rule. On [None] the original caller
      evaluates the primal under its own handlers. *)
  val forward_jvp : Unary_rule.t -> Value0.t -> Value0.t option

  module Rule : sig
    type derivative =
      | Jvp of
          (input:Value_tree.t
           -> primal:Value_tree.t
           -> tangent:Value_tree.t
           -> Value_tree.t)
      | Vjp of
          { forward : Value_tree.t -> value:Value_tree.t * residuals:Value_tree.t
          ; backward : residuals:Value_tree.t -> cotangents:Value_tree.t -> Value_tree.t
          }

    type t =
      { primal : Value_tree.t -> Value_tree.t
      ; derivative : derivative
      }
  end

  val forward_rule : Rule.t -> Value_tree.t -> Value_tree.t option
  val apply_rule : Rule.t -> Value_tree.t -> Value_tree.t

  val handle_jvp_with
    :  'a Effect.Deep.effect_handler
    -> f:(unit -> 'a)
    -> handle:(Value0.t Op.t -> Value0.t)
    -> rule:(Rule.t -> Value_tree.t -> Value_tree.t option)
    -> custom:(Unary_rule.t -> Value0.t -> Value0.t option)
    -> 'a

  val handle_jvp
    :  f:(unit -> 'a)
    -> handle:(Value0.t Op.t -> Value0.t)
    -> rule:(Rule.t -> Value_tree.t -> Value_tree.t option)
    -> custom:(Unary_rule.t -> Value0.t -> Value0.t option)
    -> 'a
end
