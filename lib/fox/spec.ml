open! Core
open! Fox_core

module Schema = struct
  type t =
    | Any
    | Tensor of Dim.t list option
    | Prefixed of
        { prefix : string
        ; suffix : Dim.t list
        }
    | Optional of t
    | Node of (string * t) list
    | Named of string * t
  [@@deriving sexp_of]
end

type 'a treeable = (module Treeable.S with type t = 'a)

type 'a t =
  { treeable : 'a treeable
  ; schema : Schema.t
  }

let schema t = t.schema
let treeable t = t.treeable
let named name t = { t with schema = Named (name, t.schema) }
let tree ?(schema = Schema.Any) treeable = { treeable; schema }
let value = tree ~schema:(Tensor None) (module Value)

let tensor ?prefix dims =
  let schema : Schema.t =
    match prefix with
    | None -> Tensor (Some dims)
    | Some prefix -> Prefixed { prefix; suffix = dims }
  in
  tree ~schema (module Value)
;;

let scalar = tensor []
let unit = tree ~schema:(Node []) (module Treeable.Unit)

let option (type a) (t : a t) : a option t =
  let module T = (val t.treeable) in
  tree ~schema:(Optional t.schema) (module Treeable.Option (T))
;;

let pair (type a b) (x : a t) (y : b t) : (a * b) t =
  let module X = (val x.treeable) in
  let module Y = (val y.treeable) in
  tree
    ~schema:(Node [ "fst", x.schema; "snd", y.schema ])
    (module Treeable.Tuple2 (X) (Y))
;;

let triple (type a b c) (x : a t) (y : b t) (z : c t) : (a * b * c) t =
  let nested = pair x (pair y z) in
  let module Nested = (val nested.treeable) in
  let module Flat = struct
    type t = a * b * c

    let tree_of_t (x, y, z) = Nested.tree_of_t (x, (y, z))

    let t_of_tree tree =
      let x, (y, z) = Nested.t_of_tree tree in
      x, y, z
    ;;
  end
  in
  tree ~schema:nested.schema (module Flat)
;;

let tree_of_t (type a) (t : a t) =
  let module T = (val t.treeable) in
  T.tree_of_t
;;

let t_of_tree (type a) (t : a t) =
  let module T = (val t.treeable) in
  T.t_of_tree
;;

let map (type a b) (t : a t) ~(f : a -> b) ~(f_inverse : b -> a) =
  let module T = struct
    type t = b

    let tree_of_t x = tree_of_t t (f_inverse x)
    let t_of_tree x = f (t_of_tree t x)
  end
  in
  tree ~schema:t.schema (module T)
;;

let node fields = Value_tree.node (String.Map.of_alist_exn fields)

let record names =
  let positions = List.mapi names ~f:(fun i name -> name, i) |> String.Map.of_alist_exn in
  fun fields ->
    if Iarray.length fields <> Map.length positions
    then invalid_arg "Fox.Spec.record: wrong number of fields";
    Value_tree.node (Map.map positions ~f:(Iarray.get fields))
;;

let field t tree name = t_of_tree t (Value_tree.get_exn tree name)

type bindings =
  { dims : int String.Table.t
  ; prefixes : int iarray String.Table.t
  }

let eval_dim dim ~bindings = Dim.eval dim ~bindings:bindings.dims

let check t x ~bindings ~input ~check_requirements =
  let pending = ref [] in
  let check_prefix path prefix actual =
    match Hashtbl.find bindings.prefixes prefix with
    | None when input -> Hashtbl.set bindings.prefixes ~key:prefix ~data:actual
    | None -> raise_s [%message "Unbound shape prefix" (path : string) (prefix : string)]
    | Some expected ->
      if not ([%equal: int iarray] expected actual)
      then
        raise_s
          [%message
            "Fox shape prefix mismatch"
              (path : string)
              (prefix : string)
              (expected : int iarray)
              (actual : int iarray)]
  in
  let check_tensor path prefix expected tree =
    let actual = Value.dims (Value_tree.to_value_exn tree) in
    let offset = Iarray.length actual - List.length expected in
    if offset < 0 || (Option.is_none prefix && offset <> 0)
    then
      raise_s
        [%message
          "Fox rank mismatch"
            (path : string)
            (prefix : string option)
            (expected : Dim.t list)
            (actual : int iarray)];
    Option.iter prefix ~f:(fun name ->
      check_prefix path name (Iarray.sub actual ~pos:0 ~len:offset));
    List.iteri expected ~f:(fun i dim ->
      let axis = i + offset in
      let actual = actual.:(axis) in
      match dim with
      | Dim.Var name when input && not (Hashtbl.mem bindings.dims name) ->
        Hashtbl.set bindings.dims ~key:name ~data:actual
      | Var _ | Const _ | Add _ | Sub _ | Mul _ | Div _ | Mod _ ->
        pending := (path, axis, dim, actual) :: !pending)
  in
  let rec visit ~prefix path (schema : Schema.t) tree =
    match schema with
    | Any -> ()
    | Named (name, schema) ->
      (* Keep the transform's role when a parameter already has its own name. *)
      let path = prefix ^ name in
      visit ~prefix:(path ^ ".") path schema tree
    | Optional schema ->
      Option.iter (Value_tree.to_option_exn tree) ~f:(visit ~prefix path schema)
    | Node fields ->
      List.iter fields ~f:(fun (key, child) ->
        visit ~prefix (path ^ "." ^ key) child (Value_tree.get_exn tree key))
    | Tensor None -> ()
    | Tensor (Some dims) -> check_tensor path None dims tree
    | Prefixed { prefix; suffix } -> check_tensor path (Some prefix) suffix tree
  in
  (match t.schema with
   | Any | Tensor None -> ()
   | Tensor (Some _) | Prefixed _ | Optional _ | Node _ | Named _ ->
     visit ~prefix:"" (if input then "input" else "output") t.schema (tree_of_t t x));
  (* Bind every axis before testing requirements. Requirements such as [width > 0] guard
     arithmetic in an input or the cotangents of a VJP. *)
  check_requirements bindings;
  List.rev !pending
  |> List.iter ~f:(fun (path, axis, dim, actual) ->
    let expected = eval_dim dim ~bindings in
    if expected <> actual
    then
      raise_s
        [%message
          "Fox shape mismatch"
            (path : string)
            (axis : int)
            (dim : Dim.t)
            (expected : int)
            (actual : int)])
;;

let check_input ?(check_requirements = ignore) t x =
  let bindings = { dims = String.Table.create (); prefixes = String.Table.create () } in
  check t x ~bindings ~input:true ~check_requirements;
  bindings
;;

let check_output t x ~bindings =
  check t x ~bindings ~input:false ~check_requirements:ignore
;;
