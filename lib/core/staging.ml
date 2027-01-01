open! Core

type t =
  { mutable regions : (Value.t, Value.t Expr.body) Expr.Region.t list
  ; mutable primitive_count : int
  ; mutable equations : Value.t Expr.Eq.t list
  ; mutable replay_blocks : int Expr.Var.Map.t
  ; mutable var_name_counter : int
  ; mutable const_name_counter : int
  ; mutable vars : Expr.Var.t Value.On_id.Map.t
  ; mutable consts : Value.t Expr.Var.Map.t
  }

let create () =
  { regions = []
  ; primitive_count = 0
  ; equations = []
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

let current () =
  match Effect.perform Current with
  | exception Effect.Unhandled Current -> None
  | t -> Some t
;;

let is_active () = Option.is_some (current ())

(* Record all equations emitted by [f], including those from intervening transformation
   handlers. Use the position of the first emitted equation as a trace-local label. *)
let replay t ~blocks ~block ~f =
  let start = t.primitive_count in
  let result = f () in
  let emitted = t.primitive_count - start in
  if emitted > 0
  then (
    let block = Hashtbl.find_or_add blocks block ~default:(fun () -> start) in
    List.take t.equations emitted
    |> List.iter ~f:(fun eq ->
      t.replay_blocks <- Map.set t.replay_blocks ~key:eq.var ~data:block));
  result
;;

let replayer () =
  (* Each invocation can have a different cotangent, even when it reuses a pullback from
     the same forward pass. Scope the block renaming to this invocation. *)
  let staging = lazy (Option.map (current ()) ~f:(fun t -> t, Int.Table.create ())) in
  fun ~block ~f ->
    match Lazy.force staging with
    | None -> f ()
    | Some (t, blocks) -> replay t ~blocks ~block ~f
;;

let finish t ~parameters ~outputs ~out_tree_def =
  let return_vals =
    match Nonempty_list.of_list outputs with
    | None -> invalid_arg "Fox: a staged result needs at least one tensor"
    | Some values -> Nonempty_list.map values ~f:(intern_value t)
  in
  Expr.create_program
    ~parameters
    ~consts:t.consts
    ~equations:(List.rev t.equations)
    ~regions:(List.rev t.regions)
    ~return_vals
    ~out_tree_def
  |> fun expr -> Expr.with_replay_blocks expr t.replay_blocks
;;

let emit t ~body ~operands ~shapes =
  let results = Nonempty_list.map shapes ~f:(fun shape -> fresh_var t ~shape) in
  let operands = List.map operands ~f:(intern_value t) in
  t.regions <- { after = t.primitive_count; operands; results; body } :: t.regions;
  Nonempty_list.to_list results |> List.map ~f:(value_of_var t)
;;

let rec handle : type a. t -> f:(unit -> a) -> a =
  fun t ~f ->
  let effc : type a. a Effect.t -> ((a, _) Effect.Deep.continuation -> _) option
    = function
    | Current -> Some (fun k -> Effect.Deep.continue k t)
    | _ -> None
  in
  let f () = Effect.Deep.try_with f () { effc } in
  let f () = Control_flow.handle ~f ~scan:(scan t) in
  Fox_effect.handle ~f ~handle:(fun op ->
    let shape = Op.map op ~f:Value.shape |> Op.infer_shape_exn in
    let binder = fresh_var t ~shape in
    t.primitive_count <- t.primitive_count + 1;
    t.equations <- { var = binder; op = Op.map op ~f:(intern_value t) } :: t.equations;
    value_of_var t binder)

and trace ~shapes ~f =
  let t = create () in
  let parameters = List.map shapes ~f:(fun shape -> fresh_var t ~shape) in
  let outputs = handle t ~f:(fun () -> f (List.map parameters ~f:(value_of_var t))) in
  (* Internal traces have flat, ordered arguments. Keep names in lexical order. *)
  let out_tree_def =
    List.mapi outputs ~f:(fun i x ->
      sprintf "%08x" i, Value_tree.Def.leaf_of_shape (Value.shape x))
    |> String.Map.of_alist_exn
    |> Value_tree.Def.node
  in
  finish t ~parameters ~outputs ~out_tree_def

and trace_scan request =
  let module S = Control_flow.Scan in
  trace ~shapes:(S.shapes request) ~f:(S.step request)

and scan t request =
  let { Control_flow.Scan.steps; reverse; init; inputs; step = _ } = request in
  let body, captures = trace_scan request |> Expr.lift_captures in
  let carry = List.length init in
  let items = List.length inputs in
  let shapes =
    Nonempty_list.mapi body.return_vals ~f:(fun i atom ->
      let shape = Expr.Atom.shape atom in
      if i < carry then shape else Control_flow.Scan.prepend steps shape)
  in
  let values =
    emit
      t
      ~body:(Scan { steps; reverse; carry; items; body })
      ~operands:(init @ inputs @ captures)
      ~shapes
  in
  let #(carry, outputs) = List.split_n values carry in
  ~carry, ~outputs
;;
