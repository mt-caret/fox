open! Core
open! Effect
open! Effect.Deep

type _ Effect.t += Op : Value0.t Op.t -> Value0.t t

module Private = struct
  (* The extent is static during tracing, even under nested AD handlers. *)
  type _ Effect.t += Axis_size : int t

  let axis_size () =
    match perform Axis_size with
    | exception Effect.Unhandled Axis_size -> 1
    | n -> n
  ;;

  let with_axis_size ~(replicas : int) ~f =
    let effc : type a. a Effect.t -> ((a, _) continuation -> _) option =
      fun eff ->
      match eff with
      | Axis_size -> Some (fun k -> continue k replicas)
      | _ -> None
    in
    Effect.Deep.try_with f () { effc }
  ;;

  module Unary_rule = struct
    type tangent =
      | Stop
      | Pushforward of (input:Value0.t -> primal:Value0.t -> Value0.t -> Value0.t)

    type t =
      { primal : Value0.t -> Value0.t
      ; tangent : tangent
      }
  end

  type _ Effect.t += Custom_jvp : Unary_rule.t * Value0.t -> Value0.t option t

  let forward_jvp rule value =
    match perform (Custom_jvp (rule, value)) with
    | exception Effect.Unhandled (Custom_jvp _) -> None
    | result -> result
  ;;

  let rec apply_unary (rule : Unary_rule.t) value =
    (* An outer JVP must see the same rule when differentiating the primal again. *)
    match forward_jvp { rule with primal = apply_unary rule } value with
    | None -> rule.primal value
    | Some result -> result
  ;;

  let custom_jvp ~primal ~tangent = apply_unary { primal; tangent = Pushforward tangent }

  module Rule = struct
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

  type _ Effect.t += Rule : Rule.t * Value_tree.t -> Value_tree.t option t

  let forward_rule rule input =
    match perform (Rule (rule, input)) with
    | exception Effect.Unhandled (Rule _) -> None
    | result -> result
  ;;

  let rec apply_rule rule input =
    match forward_rule { rule with primal = apply_rule rule } input with
    | None -> rule.primal input
    | Some result -> result
  ;;

  let handle_jvp_with
    fallback
    ~f
    ~(handle : Value0.t Op.t -> Value0.t)
    ~(rule : Rule.t -> Value_tree.t -> Value_tree.t option)
    ~(custom : Unary_rule.t -> Value0.t -> Value0.t option)
    =
    let run k f arg =
      match f arg with
      | value -> continue k value
      | exception exn -> discontinue_with_backtrace k exn (Backtrace.Exn.most_recent ())
    in
    let effc : type a. a Effect.t -> ((a, _) continuation -> _) option =
      fun eff ->
      match eff with
      | Op op -> Some (fun k -> run k handle op)
      | Rule (r, input) -> Some (fun k -> run k (rule r) input)
      | Custom_jvp (rule, value) -> Some (fun k -> run k (custom rule) value)
      | other -> fallback.effc other
    in
    Effect.Deep.try_with f () { effc }
  ;;

  let handle_jvp ~f = handle_jvp_with { effc = (fun _ -> None) } ~f
end

let handle ~f ~handle =
  Private.handle_jvp ~f ~handle ~rule:(fun _ _ -> None) ~custom:(fun _ _ -> None)
;;
