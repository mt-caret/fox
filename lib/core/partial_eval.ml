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

(* The partial-evaluation tracer. [Known] inputs are evaluated through; an op with any
   [Unknown] operand is recorded as an equation and produces a fresh [Unknown]. *)
module Tracer = struct
  type t =
    { mutable equations : Value.t Expr.Eq.t list
    ; mutable name_counter : int
    ; type_id : Partial_value.t Type_equal.Id.t
    }

  let create () =
    { equations = []
    ; name_counter = 0
    ; type_id = Type_equal.Id.create ~name:"Partial_value" [%sexp_of: Partial_value.t]
    }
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

  let lift t value =
    Value.coerce value ~type_id:t.type_id
    |> Option.value ~default:(Partial_value.Known value)
  ;;

  let value_to_atom = function
    | Partial_value.Unknown var -> Expr.Atom.Var var
    | Known value -> Value value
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
    | Known x ->
      (* The enclosing JVP needs its own dual number without our [Known] wrapper. *)
      Option.map (Fox_effect.Private.forward_jvp rule x) ~f:(fun y ->
        to_value t (Known y))
  ;;

  let handle (t : t) ~f =
    Fox_effect.Private.handle_jvp ~f ~custom:(custom t) ~handle:(fun op ->
      let op = Op.map op ~f:(lift t) in
      let result : Partial_value.t =
        match known_operands op with
        | Some known -> Known (Op.eval (module Value) known)
        | None ->
          let shape = Op.map op ~f:Partial_value.shape |> Op.infer_shape_exn in
          let binder = fresh_var t ~shape in
          t.equations <- { var = binder; op = Op.map op ~f:value_to_atom } :: t.equations;
          Unknown binder
      in
      to_value t result)
  ;;

  let equations t = List.rev t.equations
end

let partially_apply_expr_flat
  (inputs : Partial_value.t list)
  ~(f : Value.t list -> Value.t list * Value.t list * Value_tree.Def.t)
  : Value.t list * Value.t Expr.t
  =
  let partial = Tracer.create () in
  let known_outputs, traced_outputs, out_tree_def =
    Tracer.handle partial ~f:(fun () -> List.map inputs ~f:(Tracer.to_value partial) |> f)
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
  ( known_outputs
  , match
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
    | expr -> expr )
;;
