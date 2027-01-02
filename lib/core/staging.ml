open! Core

type marks =
  { replays : int Expr.Var.Map.t
  ; checkpoints : Remat_scope.label Expr.Var.Map.t
  }

let no_marks = { replays = Expr.Var.Map.empty; checkpoints = Expr.Var.Map.empty }

type 'body scope =
  { mutable regions : (Value.t, 'body) Expr.Region.t list
  ; mutable primitive_count : int
  ; mutable equations : Value.t Expr.Eq.t list
  ; mutable marks : marks
  ; mutable next_marker : int
  ; replay : int option ref
  ; checkpoint : Remat_scope.label option ref
  ; mutable var_name_counter : int
  ; mutable const_name_counter : int
  ; mutable vars : Expr.Var.t Value.On_id.Map.t
  ; mutable consts : Value.t Expr.Var.Map.t
  }

type t = Value.t Expr.body scope
type active = Active : _ scope -> active
type call = Value.t list -> Value.t list
type 'a staged = (Value.t, 'a) Expr.program * marks
type deferred = call staged

(* An AD transform stages a temporary derivative before it knows the residuals. Keep
   higher-order rules in that program. The final trace can only emit structural bodies. *)
type _ target =
  | Final : Value.t Expr.body target
  | Derivative :
      { evaluate : deferred -> call
      ; primal : Value.t Expr.t -> call
      }
      -> call target

let create () =
  { regions = []
  ; primitive_count = 0
  ; equations = []
  ; marks = no_marks
  ; next_marker = 0
  ; replay = ref None
  ; checkpoint = ref None
  ; var_name_counter = 0
  ; const_name_counter = 0
  ; vars = Value.On_id.Map.empty
  ; consts = Expr.Var.Map.empty
  }
;;

let fresh_marker t =
  let id = t.next_marker in
  t.next_marker <- id + 1;
  id
;;

let fresh_var t ~shape =
  let name = [%string "v_%{t.var_name_counter#Int}"] in
  t.var_name_counter <- t.var_name_counter + 1;
  let var = { Expr.Var.name; shape } in
  Option.iter !(t.replay) ~f:(fun data ->
    let replays = Map.set t.marks.replays ~key:var ~data in
    t.marks <- { t.marks with replays });
  Option.iter !(t.checkpoint) ~f:(fun data ->
    let checkpoints = Map.set t.marks.checkpoints ~key:var ~data in
    t.marks <- { t.marks with checkpoints });
  var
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

type _ Effect.t += Current : active Effect.t

let current () =
  match Effect.perform Current with
  | exception Effect.Unhandled Current -> None
  | t -> Some t
;;

let is_active () = Option.is_some (current ())

(* Mark binders as they are issued, including the results of a deferred call. A
   trace-local label suffices because every replay is renamed at evaluation. *)
let replay t ~blocks ~block ~f =
  match !(t.replay) with
  | Some _ -> f ()
  | None ->
    let data = Hashtbl.find_or_add blocks block ~default:(fun () -> fresh_marker t) in
    Ref.set_temporarily t.replay (Some data) ~f
;;

let replayer () =
  (* Each invocation can have a different cotangent, even when it reuses a pullback from
     the same forward pass. Scope the block renaming to this invocation. *)
  let staging = lazy (Option.map (current ()) ~f:(fun t -> t, Int.Table.create ())) in
  fun ~block ~f ->
    match Lazy.force staging with
    | None -> f ()
    | Some (Active t, blocks) -> replay t ~blocks ~block ~f
;;

(* Wait for the block's other inputs before gathering its full parameters. Otherwise
   independent gathers can all run at the start of the forward pass. *)
let with_gather_barrier ~f =
  match current () with
  | None -> f ()
  | Some (Active t) ->
    let start = t.primitive_count in
    let result = f () in
    let equations = List.take t.equations (t.primitive_count - start) in
    (* Preserve any existing boundaries imposed by a nested derivative. *)
    if List.exists equations ~f:(fun eq -> Op.is_replayed_gather eq.op)
       && not (List.exists equations ~f:(fun eq -> Map.mem t.marks.replays eq.var))
    then (
      let data = fresh_marker t in
      let replays =
        List.fold equations ~init:t.marks.replays ~f:(fun acc eq ->
          Map.set acc ~key:eq.var ~data)
      in
      t.marks <- { t.marks with replays });
    result
;;

let finish_trace t ~parameters ~outputs ~out_tree_def =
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
  |> fun expr -> expr, t.marks
;;

let final (expr, marks) = Expr.with_replay_blocks expr marks.replays

let finish t ~parameters ~outputs ~out_tree_def =
  finish_trace t ~parameters ~outputs ~out_tree_def |> final
;;

let emit t ~body ~operands ~shapes =
  let results = Nonempty_list.map shapes ~f:(fun shape -> fresh_var t ~shape) in
  let operands = List.map operands ~f:(intern_value t) in
  t.regions <- { after = t.primitive_count; operands; results; body } :: t.regions;
  Nonempty_list.to_list results |> List.map ~f:(value_of_var t)
;;

let flat_def outputs =
  List.mapi outputs ~f:(fun i x ->
    sprintf "%08x" i, Value_tree.Def.leaf_of_shape (Value.shape x))
  |> String.Map.of_alist_exn
  |> Value_tree.Def.node
;;

let defer (t : call scope) ~trace ~evaluate ~primal ~apply input =
  (* Trace the primal once to get its result shapes. When the surrounding AD pass later
     sees the call it receives the original rule with the already traced primal. *)
  let inputs = Value_tree.to_def input in
  let outputs = Set_once.create () in
  let args = Value_tree.flatten input in
  let body : Value.t Expr.t =
    trace ~shapes:(List.map args ~f:Value.shape) ~f:(fun args ->
      let output = primal (Value_tree.unflatten args ~def:inputs) in
      Set_once.set_exn outputs ~here:[%here] (Value_tree.to_def output);
      Value_tree.flatten output)
  in
  let outputs = Set_once.get_exn outputs in
  let primal input =
    evaluate body (Value_tree.flatten input) |> Value_tree.unflatten ~def:outputs
  in
  let call args =
    apply ~primal (Value_tree.unflatten args ~def:inputs) |> Value_tree.flatten
  in
  emit
    t
    ~body:call
    ~operands:args
    ~shapes:(Nonempty_list.map body.return_vals ~f:Expr.Atom.shape)
  |> Value_tree.unflatten ~def:outputs
;;

let rec run : type a b. b target -> b scope -> f:(unit -> a) -> a =
  fun target t ~f ->
  let effc : type a. a Effect.t -> ((a, _) Effect.Deep.continuation -> _) option
    = function
    | Current -> Some (fun k -> Effect.Deep.continue k (Active t))
    | Remat_scope.Current policy ->
      (match target with
       | Final -> None
       | Derivative _ ->
         Some
           (fun k ->
             Effect.Deep.continue
               k
               (Remat_scope.bind t.checkpoint ~create:(fun () ->
                  { id = fresh_marker t; policy }))))
    | _ -> None
  in
  let f () = Effect.Deep.try_with f () { effc } in
  let f () = Control_flow.handle ~f ~scan:(scan target t) ~cond:(cond target t) in
  let handle op =
    let shape = Op.map op ~f:Value.shape |> Op.infer_shape_exn in
    let binder = fresh_var t ~shape in
    t.primitive_count <- t.primitive_count + 1;
    t.equations <- { var = binder; op = Op.map op ~f:(intern_value t) } :: t.equations;
    value_of_var t binder
  in
  match target with
  | Final -> Fox_effect.handle ~f ~handle
  | Derivative { primal; evaluate = _ } ->
    let trace ~shapes ~f = program Final ~shapes ~f |> final in
    let defer = defer t ~trace ~evaluate:primal in
    let custom (rule : Fox_effect.Private.Unary_rule.t) x =
      let values = Value_tree.of_value in
      let value = Value_tree.to_value_exn in
      let apply ~primal input =
        Fox_effect.Private.custom_jvp
          ~primal:(fun x -> primal (values x) |> value)
          ~tangent:rule.tangent
          (value input)
        |> values
      in
      let primal tree = rule.primal (value tree) |> values in
      Some (defer ~primal ~apply (values x) |> value)
    in
    let rule (rule : Fox_effect.Private.Rule.t) input =
      let apply ~primal = Fox_effect.Private.apply_rule { rule with primal } in
      Some (defer ~primal:rule.primal ~apply input)
    in
    Fox_effect.Private.handle_jvp ~f ~custom ~rule ~handle

and program
  : type b. b target -> shapes:Shape.t list -> f:call -> (Value.t, b) Expr.program * marks
  =
  fun target ~shapes ~f ->
  let t = create () in
  let parameters = List.map shapes ~f:(fun shape -> fresh_var t ~shape) in
  let outputs = run target t ~f:(fun () -> f (List.map parameters ~f:(value_of_var t))) in
  finish_trace t ~parameters ~outputs ~out_tree_def:(flat_def outputs)

and scan_body
  : type b. b target -> Control_flow.Scan.t -> (Value.t, b) Expr.program * marks
  =
  fun target request ->
  let module S = Control_flow.Scan in
  program target ~shapes:(S.shapes request) ~f:(S.step request)

and scan : type b. b target -> b scope -> Control_flow.Scan.t -> Control_flow.Scan.result =
  fun target t request ->
  let { Control_flow.Scan.steps; reverse; init; inputs; step = _ } = request in
  let body, marks = scan_body target request in
  let body, captures = Expr.lift_captures body in
  let carry = List.length init in
  let items = List.length inputs in
  let shapes =
    Nonempty_list.mapi body.return_vals ~f:(fun i atom ->
      let shape = Expr.Atom.shape atom in
      if i < carry then shape else Control_flow.Scan.prepend steps shape)
  in
  let body : b =
    match target with
    | Final -> Scan { steps; reverse; carry; items; body = final (body, marks) }
    | Derivative { evaluate; primal = _ } ->
      Control_flow.call_scan ~steps ~reverse ~carry ~items ~body:(evaluate (body, marks))
  in
  let values = emit t ~body ~operands:(init @ inputs @ captures) ~shapes in
  let #(carry, outputs) = List.split_n values carry in
  ~carry, ~outputs

and branches
  : type b. b target -> Control_flow.Cond.t -> on_true:b staged * on_false:b staged
  =
  fun target request ->
  let shapes = List.map request.inputs ~f:Value.shape in
  let on_true = program target ~shapes ~f:request.on_true in
  let on_false = program target ~shapes ~f:request.on_false in
  if not
       ([%compare.equal: Value_tree.Def.t]
          (fst on_true).out_tree_def
          (fst on_false).out_tree_def)
  then invalid_arg "Fox.Control.cond: branch outputs differ in shape or type";
  ~on_true, ~on_false

and cond : type b. b target -> b scope -> Control_flow.Cond.t -> Value.t list =
  fun target t request ->
  let ~on_true, ~on_false = branches target request in
  let lift (expr, marks) =
    let expr, captures = Expr.lift_captures expr in
    (expr, marks), captures
  in
  let on_true, yes = lift on_true in
  let on_false, no = lift on_false in
  let inputs = List.length request.inputs in
  let body : b =
    match target with
    | Final -> Cond { inputs; on_true = final on_true; on_false = final on_false }
    | Derivative { evaluate; primal = _ } ->
      Control_flow.call_cond
        ~inputs
        ~true_captures:(List.length yes)
        ~on_true:(evaluate on_true)
        ~on_false:(evaluate on_false)
  in
  emit
    t
    ~body
    ~operands:((request.predicate :: request.inputs) @ yes @ no)
    ~shapes:(Nonempty_list.map (fst on_true).return_vals ~f:Expr.Atom.shape)
;;

let handle t ~f = run Final t ~f
let trace_scan request = scan_body Final request |> final

let trace_cond request =
  let ~on_true, ~on_false = branches Final request in
  ~on_true:(final on_true), ~on_false:(final on_false)
;;

module Derivative = struct
  type t = deferred

  let trace ~evaluate ~primal = program (Derivative { evaluate; primal })
end
