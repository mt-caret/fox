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

  let type_id = Type_equal.Id.create ~name:"Partial_value" [%sexp_of: t]
end

(* During a checkpoint, remember how to recompute each known result. The table is indexed
   by ID so it never keeps the forward activations alive. Only recipes that become
   operands of the linear computation survive the checkpoint. *)
module Checkpoint = struct
  type t =
    { id : Id.t
    ; recipes : Value.t Int.Table.t
    }

  type recipe =
    { block : Id.t
    ; op : Value.t Op.t
    }

  let type_id : recipe Type_equal.Id.t =
    Type_equal.Id.create ~name:"Rematerialize" sexp_of_opaque
  ;;

  let create () = { id = Id.create (); recipes = Int.Table.create () }
  let key (Value.T { id; _ }) = (id :> int)
  let residual t value = Hashtbl.find t.recipes (key value) |> Option.value ~default:value

  let record t op result =
    let value = { block = t.id; op = Op.map op ~f:(residual t) } in
    let recipe = Value.create ~type_id ~value ~shape:(Value.shape result) in
    Hashtbl.set t.recipes ~key:(key result) ~data:recipe
  ;;

  (* Each pullback invocation gets a fresh cache. Drop the previous block on the first
     access to another so a chain of checkpoints needs one block at a time. *)
  let materializer () =
    let replay = Staging.replayer () in
    let current = ref None in
    let cache = Int.Table.create () in
    let rec materialize value =
      match Value.coerce value ~type_id with
      | None -> value
      | Some { block; op } ->
        (match !current with
         | Some id when Id.equal id block -> ()
         | None | Some _ ->
           Hashtbl.clear cache;
           current := Some block);
        let key = key value in
        (match Hashtbl.find cache key with
         | Some result -> result
         | None ->
           let result = replay ~block (Op.map op ~f:materialize) in
           Hashtbl.set cache ~key ~data:result;
           result)
    in
    materialize
  ;;
end

(* The partial-evaluation tracer. [Known] inputs are evaluated through; an op with any
   [Unknown] operand is recorded as an equation and produces a fresh [Unknown]. *)
module Tracer = struct
  type t =
    { mutable equations : Value.t Expr.Eq.t list
    ; mutable name_counter : int
    ; mutable vars : Expr.Var.Set.t
    ; checkpoint : Checkpoint.t option ref
    ; mutable checkpointed : bool
    }

  let create () =
    { equations = []
    ; name_counter = 0
    ; vars = Expr.Var.Set.empty
    ; checkpoint = ref None
    ; checkpointed = false
    }
  ;;

  (* Scope this setting to the innermost partial evaluator. The user function remains
     under all surrounding effect handlers, including JVP and staging. *)
  type _ Effect.t += Current : t Effect.t

  let remat ~f x =
    match Effect.perform Current with
    | exception Effect.Unhandled Current -> f x
    | t ->
      (match !(t.checkpoint) with
       | Some _ -> f x
       | None ->
         t.checkpointed <- true;
         Ref.set_temporarily t.checkpoint (Some (Checkpoint.create ())) ~f:(fun () -> f x))
  ;;

  let fresh_var t ~shape =
    let name = [%string "p_%{t.name_counter#Int}"] in
    t.name_counter <- t.name_counter + 1;
    let var : Expr.Var.t = { name; shape } in
    t.vars <- Set.add t.vars var;
    var
  ;;

  let lift value =
    Value.coerce value ~type_id:Partial_value.type_id
    |> Option.value ~default:(Partial_value.Known value)
  ;;

  let value_to_atom t = function
    | Partial_value.Unknown var -> Expr.Atom.Var var
    | Known value ->
      let residual =
        match !(t.checkpoint) with
        | None -> value
        | Some checkpoint -> Checkpoint.residual checkpoint value
      in
      Expr.Atom.of_value residual ~vars:t.vars
  ;;

  let known_operands op =
    With_return.with_return (fun r ->
      Some
        (Op.map op ~f:(function
          | Partial_value.Known value -> value
          | Unknown _ -> r.return None)))
  ;;

  let handle (t : t) ~f =
    let effc : type a. a Effect.t -> ((a, _) Effect.Deep.continuation -> _) option
      = function
      | Current -> Some (fun k -> Effect.Deep.continue k t)
      | _ -> None
    in
    let f () = Effect.Deep.try_with f () { effc } in
    Fox_effect.handle ~f ~handle:(fun op ->
      let op = Op.map op ~f:lift in
      let result : Partial_value.t =
        match known_operands op with
        | Some known ->
          let result = Op.eval (module Value) known in
          Option.iter !(t.checkpoint) ~f:(fun checkpoint ->
            Checkpoint.record checkpoint known result);
          Known result
        | None ->
          let shape = Op.map op ~f:Partial_value.shape |> Op.infer_shape_exn in
          let binder = fresh_var t ~shape in
          t.equations
          <- { var = binder; op = Op.map op ~f:(value_to_atom t) } :: t.equations;
          Unknown binder
      in
      Value.create
        ~value:result
        ~type_id:Partial_value.type_id
        ~shape:(Partial_value.shape result))
  ;;

  let equations t = List.rev t.equations
end

let remat = Tracer.remat
let materializer = Checkpoint.materializer

type linearization =
  { primal_outputs : Value.t list
  ; expr : Value.t Expr.t
  ; checkpointed : bool
  }

let partially_apply_expr_flat
  (inputs : Partial_value.t list)
  ~(f : Value.t list -> Value.t list * Value.t list * Value_tree.Def.t)
  : linearization
  =
  let partial = Tracer.create () in
  let known_outputs, traced_outputs, out_tree_def =
    Tracer.handle partial ~f:(fun () ->
      List.map inputs ~f:(fun input ->
        Value.create
          ~value:input
          ~type_id:Partial_value.type_id
          ~shape:(Partial_value.shape input))
      |> f)
  in
  let known_outputs =
    List.map known_outputs ~f:(fun output ->
      match Tracer.lift output with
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
      match Tracer.lift output with
      | Known value -> Value value
      | Unknown var -> Var var)
  in
  let expr =
    match
      Expr.create
        ~parameters:
          (List.filter_map inputs ~f:(function
            | Partial_value.Known _ -> None
            | Unknown var -> Some var))
        ~consts:Expr.Var.Map.empty
        ~equations:(Tracer.equations partial)
        ~return_vals:(Nonempty_list.of_list_exn return_vals)
        ~out_tree_def
    with
    | exception exn ->
      raise_s
        [%message "Failed to create expr" (exn : exn) (inputs : Partial_value.t list)]
    | expr -> expr
  in
  { primal_outputs = known_outputs; expr; checkpointed = partial.checkpointed }
;;
