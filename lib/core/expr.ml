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

(* Interleave each region immediately after [after] primitive equations. This preserves
   the existing primitive-only representation for optimizers while making the ordering of
   calls (including adjacent calls) explicit. The body type is different for an executable
   program and a transient linearization. *)
module Region = struct
  type ('a, 'body) t =
    { after : int
    ; operands : 'a Atom.t list
    ; results : Var.t Nonempty_list.t
    ; body : 'body
    }
  [@@deriving sexp_of, compare, hash]
end

type ('a, 'body) program =
  { parameters : Var.t list
  ; consts : 'a Map.M(Var).t
  ; equations : 'a Eq.t list
  ; regions : ('a, 'body) Region.t list [@sexp.omit_nil]
  ; replay_blocks : int Map.M(Var).t
  ; return_vals : 'a Atom.t Nonempty_list.t
  ; out_tree_def : Value_tree.Def.t
  }
[@@deriving sexp_of, compare, hash, fields ~getters]

(* Child programs take their invariant captures as extra parameters after the arguments
   consumed by the region. Every value in a cache key is now structural. *)
type 'a body =
  | Scan of
      { steps : int
      ; reverse : bool
      ; carry : int
      ; items : int
      ; body : ('a, 'a body) program
      }
  | Cond of
      { inputs : int
      ; on_true : ('a, 'a body) program
      ; on_false : ('a, 'a body) program
      }
[@@deriving sexp_of, compare, hash]

type 'a t = ('a, 'a body) program [@@deriving sexp_of, compare, hash]

let without_regions_exn t : _ t =
  match t.regions with
  | [] -> { t with regions = [] }
  | _ :: _ -> invalid_arg "Fox: a reverse-only rule has no forward linearization"
;;

let fold t ~direction ~init ~primitive ~region =
  let equations, regions, start, increment =
    match direction with
    | `Forward -> t.equations, t.regions, 0, 1
    | `Reverse -> List.rev t.equations, List.rev t.regions, List.length t.equations, -1
  in
  let rec loop i acc equations (regions : (_, _) Region.t list) =
    match regions with
    | r :: rs when i = r.after -> loop i (region acc r) equations rs
    | _ ->
      (match equations, regions with
       | [], [] -> acc
       | [], _ -> invalid_arg "Fox: invalid region position"
       | e :: es, rs -> loop (i + increment) (primitive acc e) es rs)
  in
  loop start init equations regions
;;

let lift_captures t =
  let parameters = t.parameters @ Map.keys t.consts in
  { t with parameters; consts = Var.Map.empty }, Map.data t.consts
;;

let rec map t ~f =
  let map_body = function
    | Scan s -> Scan { s with body = map s.body ~f }
    | Cond { inputs; on_true; on_false } ->
      Cond { inputs; on_true = map on_true ~f; on_false = map on_false ~f }
  in
  { t with
    consts = Map.map t.consts ~f
  ; regions =
      List.map t.regions ~f:(fun r ->
        { r with body = map_body r.body; operands = List.map r.operands ~f:(Atom.map ~f) })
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
    let regions =
      List.map t.regions ~f:(fun r -> { r with operands = List.map r.operands ~f:embed })
    in
    { t with
      consts
    ; equations
    ; regions
    ; return_vals = Nonempty_list.map t.return_vals ~f:embed
    })
;;

let to_string_hum
  ({ parameters
   ; consts
   ; equations = _
   ; regions = _
   ; return_vals
   ; out_tree_def = _
   ; replay_blocks = _
   } as t)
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
    fold
      t
      ~direction:`Reverse
      ~init:[]
      ~primitive:(fun lines eq -> Eq.to_string ~value_to_string eq :: lines)
      ~region:(fun lines { after = _; operands; results; body = _ } ->
        let inputs =
          List.map operands ~f:(Atom.to_string ~value_to_string)
          |> String.concat ~sep:", "
        in
        let outputs =
          List.map (Nonempty_list.to_list results) ~f:Var.name |> String.concat ~sep:", "
        in
        [%string "%{outputs} = call(%{inputs});"] :: lines)
    |> String.concat ~sep:"\n"
  in
  let return_vals =
    Nonempty_list.to_list return_vals
    |> List.map ~f:(Atom.to_string ~value_to_string)
    |> String.concat ~sep:", "
  in
  [%string "%{parameters#String} ->%{consts}\n%{equations#String}\n( %{return_vals} )"]
;;

let validate
  ({ parameters
   ; consts
   ; equations = _
   ; regions = _
   ; return_vals
   ; out_tree_def = _
   ; replay_blocks = _
   } as t)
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
    fold
      t
      ~init:env
      ~direction:`Forward
      ~region:(fun env { after = _; operands; results; body = _ } ->
        validate_atoms ~env operands;
        Nonempty_list.fold results ~init:env ~f:Set.add)
      ~primitive:(fun env { var; op } ->
        Op.to_list op |> validate_atoms ~env;
        Set.add env var)
  in
  Nonempty_list.to_list return_vals |> validate_atoms ~env
;;

let create_program ~parameters ~consts ~equations ~regions ~return_vals ~out_tree_def =
  let t =
    { parameters
    ; consts
    ; equations
    ; regions
    ; return_vals
    ; out_tree_def
    ; replay_blocks = Var.Map.empty
    }
  in
  validate t;
  t
;;

let create ~parameters ~consts ~equations ~return_vals ~out_tree_def =
  create_program ~parameters ~consts ~equations ~regions:[] ~return_vals ~out_tree_def
;;

let with_replay_blocks t groups =
  match Map.is_empty groups with
  | true -> t
  | false ->
    (* A common barrier needs every input in scope at the first equation. A gap can
       introduce new inputs, so a later run of the same group starts a fresh block. *)
    let _, _, replay_blocks =
      fold
        t
        ~direction:`Forward
        ~init:(None, -1, Var.Map.empty)
        ~region:(fun (_, index, blocks) _ -> None, index, blocks)
        ~primitive:(fun (previous, index, blocks) { var; op = _ } ->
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
