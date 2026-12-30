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
    type t =
      { primal : Value0.t -> Value0.t
      ; tangent : input:Value0.t -> primal:Value0.t -> Value0.t -> Value0.t
      }
  end

  type _ Effect.t += Custom_jvp : Unary_rule.t * Value0.t -> Value0.t option t

  let forward_jvp rule value =
    match perform (Custom_jvp (rule, value)) with
    | exception Effect.Unhandled (Custom_jvp _) -> None
    | result -> result
  ;;

  let rec custom_jvp ~primal ~tangent value =
    (* An outer JVP must see the same rule when differentiating the primal again. *)
    match forward_jvp { primal = custom_jvp ~primal ~tangent; tangent } value with
    | None -> primal value
    | Some result -> result
  ;;

  let handle_jvp
    ~f
    ~(handle : Value0.t Op.t -> Value0.t)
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
      | Custom_jvp (rule, value) -> Some (fun k -> run k (custom rule) value)
      | _ -> None
    in
    Effect.Deep.try_with f () { effc }
  ;;
end

let handle ~f ~handle = Private.handle_jvp ~f ~handle ~custom:(fun _ _ -> None)
