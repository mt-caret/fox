open! Core

type t =
  { mutable equations : Value.t Expr.Eq.t list
  ; mutable block_ids : int Int.Map.t
  ; mutable replay_blocks : int Expr.Var.Map.t
  ; mutable var_name_counter : int
  ; mutable const_name_counter : int
  ; mutable vars : Expr.Var.Set.t
  ; mutable consts : Expr.Var.t Value.On_id.Map.t
  }

let create () =
  { equations = []
  ; block_ids = Int.Map.empty
  ; replay_blocks = Expr.Var.Map.empty
  ; var_name_counter = 0
  ; const_name_counter = 0
  ; vars = Expr.Var.Set.empty
  ; consts = Value.On_id.Map.empty
  }
;;

let fresh_var t ~shape =
  let name = [%string "v_%{t.var_name_counter#Int}"] in
  t.var_name_counter <- t.var_name_counter + 1;
  let var : Expr.Var.t = { name; shape } in
  t.vars <- Set.add t.vars var;
  var
;;

let intern_value t value : Value.t Expr.Atom.t =
  match Expr.Atom.of_value ~vars:t.vars value with
  | Var var -> Var var
  | Value value ->
    (match Map.find t.consts value with
     | Some const -> Var const
     | None ->
       let name = [%string "c_%{t.const_name_counter#Int}"] in
       t.const_name_counter <- t.const_name_counter + 1;
       let const : Expr.Var.t = { name; shape = Value.shape value } in
       t.consts <- Map.add_exn t.consts ~key:value ~data:const;
       t.vars <- Set.add t.vars const;
       Var const)
;;

type _ Effect.t += Current : t Effect.t

(* Record all equations emitted by one replayed operation, including equations produced by
   intervening transformation handlers. Operand subgraphs have already been replayed and
   recorded separately. Renumber block identities by first use so equivalent traces share
   their compilation cache entries. *)
let replay t ~block op =
  let start = t.var_name_counter in
  let result = Op.eval (module Value) op in
  let emitted = t.var_name_counter - start in
  if emitted > 0
  then (
    let block =
      match Map.find t.block_ids (block : Id.t :> int) with
      | Some index -> index
      | None ->
        let index = Map.length t.block_ids in
        t.block_ids <- Map.set t.block_ids ~key:(block :> int) ~data:index;
        index
    in
    List.take t.equations emitted
    |> List.iter ~f:(fun eq ->
      t.replay_blocks <- Map.set t.replay_blocks ~key:eq.var ~data:block));
  result
;;

let replayer () =
  let staging =
    lazy
      (match Effect.perform Current with
       | exception Effect.Unhandled Current -> None
       | t -> Some t)
  in
  fun ~block op ->
    match Lazy.force staging with
    | None -> Op.eval (module Value) op
    | Some t -> replay t ~block op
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
    Value.create ~value:binder ~type_id:Expr.Var.type_id ~shape)
;;

let equations t = List.rev t.equations

let consts_map t =
  Map.to_alist t.consts |> List.map ~f:Tuple2.swap |> Expr.Var.Map.of_alist_exn
;;
