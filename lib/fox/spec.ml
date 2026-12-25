open! Core
open! Fox_core

module Schema = struct
  type t =
    | Any
    | Tensor of Dim.t list option
    | Node of (string * t) list
    | Named of string * t
  [@@deriving sexp_of]
end

type 'a treeable = (module Treeable.S with type t = 'a)

type 'a t =
  { treeable : 'a treeable
  ; schema : Schema.t
  ; parts : 'a parts
  }

and _ parts =
  | Opaque : 'a parts
  | Pair : 'a t * 'b t -> ('a * 'b) parts
  | Triple : 'a t * 'b t * 'c t -> ('a * 'b * 'c) parts

let schema t = t.schema
let treeable t = t.treeable
let named name t = { t with schema = Named (name, t.schema) }
let tree ?(schema = Schema.Any) treeable = { treeable; schema; parts = Opaque }
let value = tree ~schema:(Tensor None) (module Value)
let tensor dims = tree ~schema:(Tensor (Some dims)) (module Value)
let scalar = tensor []

let pair (type a b) (x : a t) (y : b t) : (a * b) t =
  let module X = (val x.treeable) in
  let module Y = (val y.treeable) in
  { treeable = (module Treeable.Tuple2 (X) (Y))
  ; schema = Node [ "fst", x.schema; "snd", y.schema ]
  ; parts = Pair (x, y)
  }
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
  { treeable = (module Flat); schema = nested.schema; parts = Triple (x, y, z) }
;;

let tree_of_t (type a) (t : a t) =
  let module T = (val t.treeable) in
  T.tree_of_t
;;

let t_of_tree (type a) (t : a t) =
  let module T = (val t.treeable) in
  T.t_of_tree
;;

let node fields = Value_tree.node (String.Map.of_alist_exn fields)
let field t tree name = t_of_tree t (Value_tree.get_exn tree name)

type (_, _) wrt =
  | All : ('a, 'a) wrt
  | Fst : ('a * 'b, 'a) wrt
  | Snd : ('a * 'b, 'b) wrt
  | First : ('a * 'b * 'c, 'a) wrt
  | Second : ('a * 'b * 'c, 'b) wrt
  | Third : ('a * 'b * 'c, 'c) wrt

let select (type a b) (t : a t) (wrt : (a, b) wrt) : b t * (a -> b) * (a -> b -> a) =
  match wrt, t.parts with
  | All, _ -> t, Fn.id, fun _ x -> x
  | Fst, Pair (x, _) -> x, fst, fun (_, y) x -> x, y
  | Snd, Pair (_, y) -> y, snd, fun (x, _) y -> x, y
  | First, Triple (x, _, _) -> x, (fun (x, _, _) -> x), fun (_, y, z) x -> x, y, z
  | Second, Triple (_, y, _) -> y, (fun (_, y, _) -> y), fun (x, _, z) y -> x, y, z
  | Third, Triple (_, _, z) -> z, (fun (_, _, z) -> z), fun (x, y, _) z -> x, y, z
  | _, Opaque ->
    invalid_arg "Fox: selecting an argument requires Spec.pair or Spec.triple"
;;

let check t x ~bindings ~input =
  let pending = ref [] in
  let rec visit path (schema : Schema.t) tree =
    match schema with
    | Any -> ()
    | Named (name, schema) -> visit name schema tree
    | Node fields ->
      List.iter fields ~f:(fun (key, child) ->
        visit (path ^ "." ^ key) child (Value_tree.get_exn tree key))
    | Tensor dims ->
      let value = Value_tree.to_value_exn tree in
      Option.iter dims ~f:(fun expected ->
        let actual = Value.dims value in
        if List.length expected <> Iarray.length actual
        then
          raise_s
            [%message
              "Fox rank mismatch"
                (path : string)
                (expected : Dim.t list)
                (actual : int iarray)];
        List.iteri expected ~f:(fun axis dim ->
          let actual = actual.:(axis) in
          match dim with
          | Var name when input && not (Hashtbl.mem bindings name) ->
            Hashtbl.set bindings ~key:name ~data:actual
          | _ -> pending := (path, axis, dim, actual) :: !pending))
  in
  (match t.schema with
   | Any | Tensor None -> ()
   | schema -> visit (if input then "input" else "output") schema (tree_of_t t x));
  (* A product may depend on a dimension bound by a later parameter. *)
  List.rev !pending
  |> List.iter ~f:(fun (path, axis, dim, actual) ->
    let expected = Dim.eval dim ~bindings in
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

let check_input t x =
  let bindings = String.Table.create () in
  check t x ~bindings ~input:true;
  bindings
;;

let check_output t x ~bindings = check t x ~bindings ~input:false
