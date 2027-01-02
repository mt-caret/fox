open! Core

module Partial_value = struct
  type t =
    | Known of Value.t
    | Unknown of Expr.Var.t
  [@@deriving sexp_of]

  let shape = function
    | Known value -> Value.shape value
    | Unknown var -> Expr.Var.shape var
  ;;
end

(* During a checkpoint, remember how to recompute each known result. The table is indexed
   by ID so it never keeps the forward activations alive. Only recipes that become
   operands of the linear computation survive the checkpoint. *)
module Checkpoint = struct
  type t =
    { id : Id.t
    ; recipes : Value.t Int.Table.t
    ; policy : [ `Recompute | `Save_products ]
    }

  module Recipe = struct
    type source =
      | Primitive of Value.t Op.t
      | Custom of Fox_effect.Private.Unary_rule.t * Value.t

    type t =
      { block : Id.t
      ; source : source
      }

    let type_id : t Type_equal.Id.t =
      Type_equal.Id.create ~name:"Rematerialize" sexp_of_opaque
    ;;
  end

  let create ~policy = { id = Id.create (); recipes = Int.Table.create (); policy }
  let key (Value.T { id; value = _; type_id = _; shape = _ }) = (id :> int)
  let residual t value = Hashtbl.find t.recipes (key value) |> Option.value ~default:value

  let save t result source =
    let value = { Recipe.block = t.id; source } in
    let recipe =
      Value.create ~type_id:Recipe.type_id ~value ~shape:(Value.shape result)
    in
    Hashtbl.set t.recipes ~key:(key result) ~data:recipe
  ;;

  let record t op result =
    match Op.checkpoint op ~policy:t.policy with
    | `Save | `Share_forward -> ()
    | `Recompute -> save t result (Primitive (Op.map op ~f:(residual t)))
  ;;

  let for_equation checkpoint op =
    match checkpoint with
    | None -> None
    | Some t ->
      (match Op.checkpoint op ~policy:t.policy with
       | `Share_forward -> None
       | `Recompute | `Save -> checkpoint)
  ;;

  let record_custom t rule ~input ~result =
    save t result (Custom (rule, residual t input))
  ;;

  (* Each pullback invocation gets a fresh cache. Drop the previous block on the first
     access to another so a chain of checkpoints needs one block at a time. *)
  let materializer () =
    let current = ref None in
    let cache = Int.Table.create () in
    let rec materialize value =
      match Value.coerce value ~type_id:Recipe.type_id with
      | None -> value
      | Some { block; source } ->
        (match !current with
         | Some id when Id.equal id block -> ()
         | None | Some _ ->
           Hashtbl.clear cache;
           current := Some block);
        let key = key value in
        (match Hashtbl.find cache key with
         | Some result -> result
         | None ->
           let result =
             match source with
             | Primitive op -> Op.eval (module Value) (Op.map op ~f:materialize)
             | Custom (rule, input) -> rule.primal (materialize input)
           in
           Hashtbl.set cache ~key ~data:result;
           result)
    in
    materialize
  ;;
end

(* Only the transient linearization stores an OCaml callback. It runs on input tangents
   during [linearize] and on output cotangents during [vjp]. Executable traces see the
   operations performed by [apply], never the closure. *)
module Linear_call = struct
  type t =
    { residuals : Value.t list
    ; accumulate_into : int option
    ; apply :
        residuals:Value.t list
        -> accumulated:Value.t option
        -> Value.t list
        -> Value.t list
    }
end

(* The partial-evaluation tracer. [Known] inputs are evaluated through; an op with any
   [Unknown] operand is recorded as an equation and produces a fresh [Unknown]. *)
module Tracer = struct
  type t =
    { mutable primitive_count : int
    ; mutable calls : (Value.t, Linear_call.t) Expr.Region.t list
    ; mutable equations : Value.t Expr.Eq.t list
    ; mutable name_counter : int
    ; type_id : Partial_value.t Type_equal.Id.t
    ; parent : t option
    ; mutable captures : Expr.Var.t Expr.Var.Map.t
    ; mutable locals : Value.On_id.Set.t
    ; checkpoint : Checkpoint.t option ref
    ; mutable blocks : int Expr.Var.Map.t
    }

  let create ?parent () =
    { parent
    ; captures = Expr.Var.Map.empty
    ; locals = Value.On_id.Set.empty
    ; primitive_count = 0
    ; calls = []
    ; equations = []
    ; name_counter = 0
    ; type_id = Type_equal.Id.create ~name:"Partial_value" [%sexp_of: Partial_value.t]
    ; checkpoint = ref None
    ; blocks = Expr.Var.Map.empty
    }
  ;;

  (* Scope this setting to the innermost partial evaluator. The user function remains
     under all surrounding effect handlers, including JVP and staging. *)
  type _ Effect.t += Current : t Effect.t

  let remat ~policy ~f x =
    (Remat_scope.current ~policy).run ~f:(fun () ->
      Staging.with_gather_barrier ~f:(fun () -> f x))
  ;;

  let fresh_var t ~shape =
    let name = [%string "p_%{t.name_counter#Int}"] in
    t.name_counter <- t.name_counter + 1;
    { Expr.Var.name; shape }
  ;;

  (* Every trace reuses the same variable names. Give its wrappers a fresh type ID so that
     values captured from an enclosing trace remain known to the inner one. *)
  let to_value t value =
    Value.create ~value ~type_id:t.type_id ~shape:(Partial_value.shape value)
  ;;

  (* Remember the identities of local primals, including parameters and nested calls. Only
     a local primal read by the derivative needs to leave a region as a residual. Captured
     values are already available outside. *)
  let local t value =
    (match t.parent, value with
     | Some _, Partial_value.Known x -> t.locals <- Set.add t.locals x
     | None, (Known _ | Unknown _) | Some _, Unknown _ -> ());
    to_value t value
  ;;

  (* A region differentiates under its parent's JVP. Each closed-over tangent becomes one
     extra parameter of the region, no matter how many times the body reads it. *)
  let rec lift t value =
    match Value.coerce value ~type_id:t.type_id, t.parent with
    | Some v, _ -> v
    | None, None -> Partial_value.Known value
    | None, Some parent ->
      (match lift parent value with
       | Known _ as v -> v
       | Unknown outer ->
         let var =
           match Map.find t.captures outer with
           | Some var -> var
           | None ->
             let var = fresh_var t ~shape:(Expr.Var.shape outer) in
             t.captures <- Map.add_exn t.captures ~key:outer ~data:var;
             var
         in
         Unknown var)
  ;;

  let residual checkpoint value =
    match checkpoint with
    | None -> value
    | Some checkpoint -> Checkpoint.residual checkpoint value
  ;;

  let value_to_atom ~checkpoint = function
    | Partial_value.Unknown var -> Expr.Atom.Var var
    | Known value -> Value (residual checkpoint value)
  ;;

  let bind t ~checkpoint ~shape =
    let var = fresh_var t ~shape in
    Option.iter checkpoint ~f:(fun { Checkpoint.id; recipes = _; policy = _ } ->
      t.blocks <- Map.set t.blocks ~key:var ~data:(id :> int));
    var
  ;;

  let record_call
    ~accumulate_into
    ~checkpoint_for_call
    ~tangents
    ~residuals
    ~output_shapes
    ~apply
    =
    let t = Effect.perform Current in
    let checkpoint = checkpoint_for_call !(t.checkpoint) in
    let operands = List.map tangents ~f:(fun x -> value_to_atom ~checkpoint (lift t x)) in
    (* Apply the same checkpoint policy to explicit and inferred residuals. A value
       without a recipe (for example a collective result) stays live. *)
    let residuals =
      List.map residuals ~f:(fun x ->
        match lift t x with
        | Known value -> residual checkpoint value
        | Unknown _ -> invalid_arg "Fox: a residual cannot depend on a tangent")
    in
    let results =
      Nonempty_list.map output_shapes ~f:(fun shape -> bind t ~checkpoint ~shape)
    in
    t.calls
    <- { after = t.primitive_count
       ; operands
       ; results
       ; body = { residuals; accumulate_into; apply }
       }
       :: t.calls;
    Nonempty_list.to_list results |> List.map ~f:(fun var -> to_value t (Unknown var))
  ;;

  let known_operands op =
    With_return.with_return (fun r ->
      Some
        (Op.map op ~f:(function
          | Partial_value.Known value -> value
          | Unknown _ -> r.return None)))
  ;;

  let custom t rule value =
    match lift t value with
    | Unknown _ -> None
    | Known input ->
      (* The enclosing JVP needs its dual number without our [Known] wrapper. Keep a
         replay recipe for this call too. Expanding just the primal operations inside a
         checkpoint would lose the custom rule in higher derivatives. *)
      Option.map (Fox_effect.Private.forward_jvp rule input) ~f:(fun result ->
        Option.iter !(t.checkpoint) ~f:(fun checkpoint ->
          Checkpoint.record_custom checkpoint rule ~input ~result);
        local t (Known result))
  ;;

  let rule t rule inputs =
    (* A nested JVP owns the outer duals. If there is no enclosing transformation,
       returning [None] runs the primal here and records its individual checkpoint
       recipes. Across an outer JVP retain the resulting primals, since an arbitrary
       user-defined rule may contain collectives. *)
    With_return.with_return (fun r ->
      let input =
        Value_tree.map inputs ~f:(fun x ->
          match lift t x with
          | Unknown _ -> r.return None
          | Known value -> value)
      in
      Option.map (Fox_effect.Private.forward_rule rule input) ~f:(fun outputs ->
        Value_tree.map outputs ~f:(fun x -> local t (Known x))))
  ;;

  let handle (t : t) ~f =
    let effc : type a. a Effect.t -> ((a, _) Effect.Deep.continuation -> _) option
      = function
      | Current -> Some (fun k -> Effect.Deep.continue k t)
      | Remat_scope.Current policy ->
        Some
          (fun k ->
            Effect.Deep.continue
              k
              (Remat_scope.bind t.checkpoint ~create:(fun () -> Checkpoint.create ~policy)))
      | _ -> None
    in
    let f () = Effect.Deep.try_with f () { effc } in
    Fox_effect.Private.handle_jvp ~f ~rule:(rule t) ~custom:(custom t) ~handle:(fun op ->
      let op = Op.map op ~f:(lift t) in
      let result : Partial_value.t =
        match known_operands op with
        | Some known ->
          let result = Op.eval (module Value) known in
          Option.iter !(t.checkpoint) ~f:(fun checkpoint ->
            Checkpoint.record checkpoint known result);
          Known result
        | None ->
          let shape = Op.map op ~f:Partial_value.shape |> Op.infer_shape_exn in
          let checkpoint = Checkpoint.for_equation !(t.checkpoint) op in
          let binder = bind t ~checkpoint ~shape in
          t.primitive_count <- t.primitive_count + 1;
          t.equations
          <- { var = binder; op = Op.map op ~f:(value_to_atom ~checkpoint) }
             :: t.equations;
          Unknown binder
      in
      local t result)
  ;;

  let equations t = List.rev t.equations
end

type scope = Tracer.t

let current () = Effect.perform Tracer.Current

let rec is_known (scope : scope) x =
  (* Unlike [Tracer.lift], a query must not add parameters to nested regions. *)
  match Value.coerce x ~type_id:scope.type_id, scope.parent with
  | Some (Unknown _), _ -> false
  | Some (Known _), _ | None, None -> true
  | None, Some parent -> is_known parent x
;;

let primal scope x =
  match Tracer.lift scope x with
  | Known value -> value
  | Unknown _ -> invalid_arg "Fox: a region argument cannot depend on a tangent"
;;

let result scope value = Tracer.local scope (Known value)

let with_primal_control ~f =
  let t = current () in
  let handle regions ~f =
    Effect.Deep.try_with (fun () -> Tracer.handle t ~f) () regions
  in
  let regions = Control_flow.forwarding ~wrap:(result t) ~unwrap:(primal t) ~handle in
  Effect.Deep.try_with f () regions
;;

let record_call ~tangents ~residuals ~output_shapes ~apply =
  Tracer.record_call
    ~accumulate_into:None
    ~checkpoint_for_call:Fn.id
    ~tangents
    ~residuals
    ~output_shapes
    ~apply:(fun ~residuals ~accumulated:_ inputs -> apply ~residuals inputs)
;;

let record_primitive ~primitive ~operands ~tangents ~shape ~accumulate_into ~apply =
  let checkpoint_for_call checkpoint =
    Checkpoint.for_equation checkpoint (Op.Custom { primitive; operands })
  in
  Tracer.record_call
    ~checkpoint_for_call
    ~accumulate_into
    ~residuals:(Iarray.to_list operands)
    ~tangents
    ~output_shapes:[ shape ]
    ~apply
  |> List.hd_exn
;;

let remat = Tracer.remat
let materializer = Checkpoint.materializer

module Linearization = struct
  type t =
    { primal_outputs : Value.t list
    ; expr : (Value.t, Linear_call.t) Expr.program
    ; blocks : int Expr.Var.Map.t
    }
end

let trace partial (inputs : Partial_value.t list) ~f =
  let known_outputs, traced_outputs, out_tree_def =
    Tracer.handle partial ~f:(fun () -> List.map inputs ~f:(Tracer.local partial) |> f)
  in
  let known_outputs =
    List.map known_outputs ~f:(fun output ->
      match Tracer.lift partial output with
      | Known value -> value
      | Unknown _ as output ->
        raise_s
          [%message
            "partially_apply_expr_flat: known output depends on an unknown input"
              (output : Partial_value.t)
              (inputs : Partial_value.t list)])
  in
  let return_vals =
    List.map traced_outputs ~f:(fun output : Value.t Expr.Atom.t ->
      match Tracer.lift partial output with
      | Known value -> Value value
      | Unknown var -> Var var)
  in
  let parameters =
    List.filter_map inputs ~f:(function
      | Partial_value.Known _ -> None
      | Unknown var -> Some var)
    @ Map.data partial.captures
  in
  let linear =
    Option.map (Nonempty_list.of_list return_vals) ~f:(fun return_vals ->
      let expr =
        Expr.create_program
          ~regions:(List.rev partial.calls)
          ~parameters
          ~consts:Expr.Var.Map.empty
          ~equations:(Tracer.equations partial)
          ~return_vals
          ~out_tree_def
      in
      { Linearization.primal_outputs = known_outputs; expr; blocks = partial.blocks })
  in
  ~primals:known_outputs, ~linear
;;

let partially_apply_expr_flat inputs ~f =
  let ~primals:_, ~linear = trace (Tracer.create ()) inputs ~f in
  Option.value_exn linear
;;

let region parent inputs ~f =
  let t = Tracer.create ~parent () in
  let ~primals, ~linear = trace t inputs ~f in
  let captures =
    Map.keys t.captures |> List.map ~f:(fun var -> Tracer.to_value parent (Unknown var))
  in
  ~primals, ~linear, ~captures, ~locals:t.locals
;;

let%expect_test "querying a parent tangent does not capture it in intervening regions" =
  let parent = Tracer.create () in
  let middle = Tracer.create ~parent () in
  let inner = Tracer.create ~parent:middle () in
  let x = Value.of_float 1. in
  let tangent = Tracer.to_value parent (Unknown { name = "dx"; shape = Value.shape x }) in
  let status =
    List.map [ x; Tracer.to_value parent (Known x); tangent ] ~f:(is_known inner)
  in
  print_s [%sexp (status : bool list)];
  [%expect {| (true true false) |}];
  let show () =
    let scopes = [ middle; inner ] in
    let captures = List.map scopes ~f:(fun t -> Map.length t.captures) in
    let names = List.map scopes ~f:(fun t -> t.name_counter) in
    print_s [%message (captures : int list) (names : int list)]
  in
  show ();
  [%expect {| ((captures (0 0)) (names (0 0))) |}];
  ignore (Tracer.lift inner tangent : Partial_value.t);
  show ();
  [%expect {| ((captures (1 1)) (names (1 1))) |}]
;;
