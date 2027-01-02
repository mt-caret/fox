open! Core

(* Capture the scope, then execute the user's function under all of its original effect
   handlers. Entering the same saved scope several times must share a single recipe table.
   Nested checkpoints continue the enclosing one. *)
type policy =
  [ `Recompute
  | `Save_products
  ]

type label =
  { id : int
  ; policy : policy
  }

type t = { run : 'a. f:(unit -> 'a) -> 'a }
type _ Effect.t += Current : policy -> t Effect.t

let bind cell ~create =
  let saved = lazy (create ()) in
  let run ~f =
    match !cell with
    | Some _ -> f ()
    | None -> Ref.set_temporarily cell (Some (Lazy.force saved)) ~f
  in
  { run }
;;

let current ~policy =
  match Effect.perform (Current policy) with
  | exception Effect.Unhandled (Current _) -> { run = (fun ~f -> f ()) }
  | scope -> scope
;;

(* Recreate checkpoints for this invocation only. Nothing from one scan step or pullback
   can become a residual of the next one. *)
let restore marks =
  if Map.is_empty marks
  then fun _ ~f -> f ()
  else (
    let scopes = Int.Table.create () in
    fun var ~f ->
      match Map.find marks var with
      | None -> f ()
      | Some { id; policy } ->
        let scope = Hashtbl.find_or_add scopes id ~default:(fun () -> current ~policy) in
        scope.run ~f)
;;
