open! Core

module General = struct
  type 'value t =
    | Leaf of 'value
    | Node of 'value t Map.M(String).t
  [@@deriving sexp, compare, hash, variants, quickcheck]

  let pair a b = node (String.Map.of_alist_exn [ "fst", a; "snd", b ])

  let get_exn (type value) (t : value t) name ~sexp_of_value =
    match t with
    | Leaf _ -> raise_s [%message "Unexpected leaf node" (t : value t) (name : string)]
    | Node children -> Map.find_exn children name
  ;;

  let rec length : _ t -> int = function
    | Leaf _ -> 1
    | Node children ->
      Map.fold children ~init:0 ~f:(fun ~key:_ ~data n -> n + length data)
  ;;

  let rec map t ~f =
    match t with
    | Leaf value -> Leaf (f value)
    | Node children -> Node (Map.map children ~f:(fun t -> map t ~f))
  ;;
end

type t = Value0.t General.t [@@deriving sexp_of]

let node = General.node
let pair = General.pair

let to_pair : t -> _ = function
  | Node children when Map.length children = 2 ->
    let open Option.Let_syntax in
    let%map first = Map.find children "fst"
    and second = Map.find children "snd" in
    ~first, ~second
  | Leaf _ | Node _ -> None
;;

let map = General.map

let num_children_exn : t -> int = function
  | Node children -> Map.length children
  | Leaf _ -> invalid_arg "Value_tree.num_children_exn: expected a node"
;;

(* The extra node distinguishes [Some None] from [None] without adding a tensor. *)
let of_option = function
  | None -> node String.Map.empty
  | Some child -> node (String.Map.singleton "some" child)
;;

let to_option_exn (t : t) =
  match t with
  | Node children when Map.is_empty children -> None
  | Node children when Map.length children = 1 -> Some (Map.find_exn children "some")
  | Leaf _ | Node _ -> raise_s [%message "Expected an option node" (t : t)]
;;

let find (t : t) name =
  match t with
  | Node children -> Map.find children name
  | Leaf _ -> None
;;

let get_exn = General.get_exn ~sexp_of_value:Value0.sexp_of_t
let of_value value = General.leaf value

let to_value_exn : t -> Value0.t = function
  | Leaf value -> value
  | Node _ as t -> raise_s [%message "Unexpected non-leaf node" (t : t)]
;;

let flatten t =
  let rec prepend (t : _ General.t) acc =
    match t with
    | Leaf value -> value :: acc
    | Node children ->
      Map.fold_right children ~init:acc ~f:(fun ~key:_ ~data acc -> prepend data acc)
  in
  prepend t []
;;

module Def = struct
  type t = Shape.t General.t [@@deriving sexp, compare, hash]

  include functor Hashable.Make

  let leaf_of_shape = General.leaf
  let leaf ~dims = leaf_of_shape { Shape.dims; type_ = T Float }
  let node = General.node
  let pair = General.pair
  let get_exn = General.get_exn ~sexp_of_value:Shape.sexp_of_t
  let create tree = General.map tree ~f:Value0.shape
  let length = General.length
  let map = General.map
  let flatten = flatten
end

let to_def = Def.create

let unflatten values ~(def : Def.t) =
  let expected_singleton values =
    raise_s [%message "Expected singleton leaf value" (values : Value0.t list)]
  in
  (match def, values with
   | Leaf _, _ :: _ :: _ -> expected_singleton values
   | Leaf _, ([] | [ _ ]) | Node _, _ -> ());
  let remaining = ref values in
  let rec fill (def : Def.t) : t =
    match def with
    | Leaf expected ->
      (match !remaining with
       | [] -> expected_singleton []
       | value :: rest ->
         remaining := rest;
         let actual = Value0.shape value in
         if not (Shape.equal actual expected)
         then
           invalid_arg
             (Sexp.to_string_hum
                [%message
                  "Value_tree.unflatten: unexpected tensor shape"
                    (expected : Shape.t)
                    (actual : Shape.t)]);
         Leaf value)
    | Node children ->
      (* [Map.fold] visits keys in increasing order, just as [flatten] does. Prepending
         keeps the keys distinct and sorted in reverse order for linear construction. *)
      Map.fold children ~init:[] ~f:(fun ~key ~data acc -> (key, fill data) :: acc)
      |> Array.of_list
      |> String.Map.of_sorted_array_unchecked
      |> node
  in
  let result = fill def in
  match !remaining with
  | [] -> result
  | remaining_values ->
    raise_s
      [%message "Values remaining after unflattening" (remaining_values : Value0.t list)]
;;
