open! Core
open! Effect
open! Effect.Deep

type _ Effect.t += Op : Value0.t Op.t -> Value0.t t

let handle ~f ~(handle : Value0.t Op.t -> Value0.t) =
  let effc : type a. a Effect.t -> ((a, _) continuation -> _) option =
    fun eff ->
    match eff with
    | Op op ->
      Some
        (fun k ->
          match handle op with
          | value -> continue k value
          | exception exn ->
            discontinue_with_backtrace k exn (Backtrace.Exn.most_recent ()))
    | _ -> None
  in
  Effect.Deep.try_with f () { effc }
;;
