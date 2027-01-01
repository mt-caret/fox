open! Core

type t =
  { mutable equations : Value.t Expr.Eq.t list
  ; mutable replay_blocks : int Expr.Var.Map.t
  ; mutable var_name_counter : int
  ; mutable const_name_counter : int
  ; mutable vars : Expr.Var.t Value.On_id.Map.t
  ; mutable consts : Value.t Expr.Var.Map.t
  }

let create () =
  { equations = []
  ; replay_blocks = Expr.Var.Map.empty
  ; var_name_counter = 0
  ; const_name_counter = 0
  ; vars = Value.On_id.Map.empty
  ; consts = Expr.Var.Map.empty
  }
;;

let fresh_var t ~shape =
  let name = [%string "v_%{t.var_name_counter#Int}"] in
  t.var_name_counter <- t.var_name_counter + 1;
  { Expr.Var.name; shape }
;;

(* Each trace starts at [v_0]. Structural equality is useful for comparing programs, but
   only the values we created here can refer to the binders of this particular trace. *)
let value_of_var t var =
  let value =
    Value.create ~value:var ~type_id:Expr.Var.type_id ~shape:(Expr.Var.shape var)
  in
  t.vars <- Map.add_exn t.vars ~key:value ~data:var;
  value
;;

let intern_value t value : Value.t Expr.Atom.t =
  match Map.find t.vars value with
  | Some var -> Var var
  | None ->
    let name = [%string "c_%{t.const_name_counter#Int}"] in
    t.const_name_counter <- t.const_name_counter + 1;
    let const : Expr.Var.t = { name; shape = Value.shape value } in
    t.vars <- Map.add_exn t.vars ~key:value ~data:const;
    t.consts <- Map.add_exn t.consts ~key:const ~data:value;
    Var const
;;

type _ Effect.t += Current : t Effect.t

let mark_block t ~block equations =
  List.iter equations ~f:(fun (eq : Value.t Expr.Eq.t) ->
    t.replay_blocks <- Map.set t.replay_blocks ~key:eq.var ~data:block)
;;

(* Record all equations emitted by [f], including those from intervening transformation
   handlers. Use the position of the first emitted equation as a trace-local label. *)
let replay t ~blocks ~block ~f =
  let start = t.var_name_counter in
  let result = f () in
  let emitted = t.var_name_counter - start in
  if emitted > 0
  then (
    let block = Hashtbl.find_or_add blocks block ~default:(fun () -> start) in
    mark_block t ~block (List.take t.equations emitted));
  result
;;

let replayer () =
  (* Each invocation can have a different cotangent, even when it reuses a pullback from
     the same forward pass. Scope the block renaming to this invocation. *)
  let staging =
    lazy
      (match Effect.perform Current with
       | exception Effect.Unhandled Current -> None
       | t -> Some (t, Int.Table.create ()))
  in
  fun ~block ~f ->
    match Lazy.force staging with
    | None -> f ()
    | Some (t, blocks) -> replay t ~blocks ~block ~f
;;

(* Wait for the block's other inputs before gathering its full parameters. Otherwise
   independent gathers can all run at the start of the forward pass. *)
let with_gather_barrier ~f =
  match Effect.perform Current with
  | exception Effect.Unhandled Current -> f ()
  | t ->
    let start = t.var_name_counter in
    let result = f () in
    let equations = List.take t.equations (t.var_name_counter - start) in
    (* Preserve any existing boundaries imposed by a nested derivative. *)
    if List.exists equations ~f:(fun eq -> Op.is_replayed_gather eq.op)
       && not (List.exists equations ~f:(fun eq -> Map.mem t.replay_blocks eq.var))
    then mark_block t ~block:start equations;
    result
;;

let replay_blocks t = t.replay_blocks

let handle (t : t) ~f =
  let effc : type a. a Effect.t -> ((a, _) Effect.Deep.continuation -> _) option
    = function
    | Current -> Some (fun k -> Effect.Deep.continue k t)
    | _ -> None
  in
  let f () = Effect.Deep.try_with f () { effc } in
  Fox_effect.handle ~f ~handle:(fun op ->
    let shape = Op.map op ~f:Value.shape |> Op.infer_shape_exn in
    let binder = fresh_var t ~shape in
    t.equations <- { var = binder; op = Op.map op ~f:(intern_value t) } :: t.equations;
    value_of_var t binder)
;;

let equations t = List.rev t.equations
let consts_map t = t.consts
