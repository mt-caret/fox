open! Core

module Var = struct
  type t =
    { name : string
    ; shape : Shape.t
    }
  [@@deriving compare, hash, sexp, fields ~getters]

  include functor Comparable.Make_plain

  let type_id = Type_equal.Id.create ~name:"Var" [%sexp_of: t]
  let dims t = shape t |> Shape.dims

  let to_string { name; shape = { dims; type_ } } =
    let dims =
      Iarray.to_list dims |> List.map ~f:Int.to_string |> String.concat ~sep:","
    in
    let type_ = [%sexp_of: Type.Packed.t] type_ |> Sexp.to_string |> String.lowercase in
    [%string "%{name}[%{dims}]: %{type_}"]
  ;;
end

module Atom = struct
  type 'v t =
    | Var of Var.t
    | Value of 'v
  [@@deriving sexp_of, compare, hash]

  let map t ~f =
    match t with
    | Var var -> Var var
    | Value value -> Value (f value)
  ;;

  let to_string t ~value_to_string =
    match t with
    | Var var -> Var.name var
    | Value value -> value_to_string value
  ;;

  let shape : Value.t t -> Shape.t = function
    | Var var -> Var.shape var
    | Value value -> Value.shape value
  ;;

  let dims t = shape t |> Shape.dims
end

module Eq = struct
  type 'v t =
    { var : Var.t
    ; op : 'v Atom.t Op.t
    }
  [@@deriving sexp_of, compare, hash, fields ~getters]

  let map { var; op } ~f = { var; op = Op.map op ~f:(Atom.map ~f) }

  let to_string { var; op } ~value_to_string =
    let op_string = Op.to_string op ~f:(Atom.to_string ~value_to_string) in
    [%string "%{var#Var} = %{op_string};"]
  ;;
end

type 'a t =
  { parameters : Var.t list
  ; consts : 'a Map.M(Var).t
  ; equations : 'a Eq.t list
  ; replay_blocks : int Map.M(Var).t
  ; return_vals : 'a Atom.t Nonempty_list.t
  ; out_tree_def : Value_tree.Def.t
  }
[@@deriving sexp_of, compare, hash, fields ~getters]

let map t ~f =
  { t with
    consts = Map.map t.consts ~f
  ; equations = List.map t.equations ~f:(Eq.map ~f)
  ; return_vals = Nonempty_list.map t.return_vals ~f:(Atom.map ~f)
  }
;;

let map_consts t ~f = { t with consts = Map.map t.consts ~f }
let mapi_consts t ~f = { t with consts = Map.mapi t.consts ~f }

let inline_consts t ~f =
  let literals, consts =
    Map.partition_map t.consts ~f:(fun x ->
      match f x with
      | None -> Second x
      | Some value -> First value)
  in
  if Map.is_empty literals
  then t
  else (
    let embed (atom : _ Atom.t) =
      match atom with
      | Value _ -> atom
      | Var var ->
        (match Map.find literals var with
         | None -> atom
         | Some value -> Atom.Value value)
    in
    let equations =
      List.map t.equations ~f:(fun eq -> { eq with op = Op.map eq.op ~f:embed })
    in
    { t with consts; equations; return_vals = Nonempty_list.map t.return_vals ~f:embed })
;;

let to_string_hum
  { parameters; consts; equations; return_vals; out_tree_def = _; replay_blocks = _ }
  ~value_to_string
  =
  let parameters = String.concat ~sep:" " (List.map parameters ~f:Var.to_string) in
  let consts =
    match Map.is_empty consts with
    | true -> ""
    | false ->
      let consts =
        Map.to_alist consts
        |> List.map ~f:(fun (var, value) ->
          [%string "  %{var#Var} = %{value_to_string value}"])
        |> String.concat ~sep:"\n"
      in
      [%string "\nconsts:\n%{consts}"]
  in
  let equations =
    String.concat ~sep:"\n" (List.map equations ~f:(Eq.to_string ~value_to_string))
  in
  let return_vals =
    Nonempty_list.to_list return_vals
    |> List.map ~f:(Atom.to_string ~value_to_string)
    |> String.concat ~sep:", "
  in
  [%string "%{parameters#String} ->%{consts}\n%{equations#String}\n( %{return_vals} )"]
;;

let validate
  ({ parameters; consts; equations; return_vals; out_tree_def = _; replay_blocks = _ } as
   t)
  =
  let env = Var.Set.of_list (parameters @ Map.keys consts) in
  let validate_atoms ~env (atoms : Value.t Atom.t list) =
    match
      List.filter_map atoms ~f:(function
        | Var var -> Some var
        | Value _ -> None)
      |> List.filter ~f:(Fn.non (Set.mem env))
    with
    | [] -> ()
    | missing_vars ->
      raise_s
        [%message
          "Undefined variable"
            (missing_vars : Var.t list)
            ~expr:(to_string_hum t ~value_to_string:Value.to_string)]
  in
  let env =
    List.fold equations ~init:env ~f:(fun env { var; op } ->
      Op.to_list op |> validate_atoms ~env;
      Set.add env var)
  in
  Nonempty_list.to_list return_vals |> validate_atoms ~env
;;

let create ~parameters ~consts ~equations ~return_vals ~out_tree_def =
  let t =
    { parameters
    ; consts
    ; equations
    ; return_vals
    ; out_tree_def
    ; replay_blocks = Var.Map.empty
    }
  in
  validate t;
  t
;;

let with_replay_blocks t groups =
  match Map.is_empty groups with
  | true -> t
  | false ->
    (* A common barrier needs every input in scope at the first equation. A gap can
       introduce new inputs, so a later run of the same group starts a fresh block. *)
    let _, _, replay_blocks =
      List.fold
        t.equations
        ~init:(None, -1, Var.Map.empty)
        ~f:(fun (previous, index, blocks) { var; op = _ } ->
          match Map.find groups var with
          | None -> None, index, blocks
          | Some group ->
            let index =
              match previous with
              | Some last when last = group -> index
              | Some _ | None -> index + 1
            in
            Some group, index, Map.add_exn blocks ~key:var ~data:index)
    in
    { t with replay_blocks }
;;

let replay_inputs t =
  List.fold t.equations ~init:Int.Map.empty ~f:(fun inputs { var; op } ->
    match Map.find t.replay_blocks var with
    | None -> inputs
    | Some block ->
      List.fold (Op.to_list op) ~init:inputs ~f:(fun inputs atom ->
        match atom with
        | Atom.Value _ -> inputs
        | Var input ->
          (match Map.find t.replay_blocks input with
           | Some origin when origin = block -> inputs
           | Some _ | None ->
             Map.update inputs block ~f:(fun vars ->
               Set.add (Option.value vars ~default:Var.Set.empty) input))))
;;
