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
    | Node children -> Map.data children |> List.sum (module Int) ~f:length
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

let get_exn = General.get_exn ~sexp_of_value:Value0.sexp_of_t
let of_value value = General.leaf value

let to_value_exn : t -> Value0.t = function
  | Leaf value -> value
  | Node _ as t -> raise_s [%message "Unexpected non-leaf node" (t : t)]
;;

let rec flatten : 'value General.t -> 'value list = function
  | Leaf value -> [ value ]
  | Node children ->
    Map.to_alist children ~key_order:`Increasing
    |> List.concat_map ~f:(fun (_name, t) -> flatten t)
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
  let flatten = flatten
end

let to_def = Def.create

let rec unflatten' values ~(def : Def.t) ~sexp_of_value : _ General.t =
  match def with
  | Leaf shape ->
    (match values with
     | [ value ] ->
       let actual = Value0.shape value in
       if not (Shape.equal actual shape)
       then
         invalid_arg
           (Sexp.to_string_hum
              [%message
                "Value_tree.unflatten: unexpected tensor shape"
                  ~expected:(shape : Shape.t)
                  (actual : Shape.t)]);
       Leaf value
     | _ -> raise_s [%message "Expected singleton leaf value" (values : value list)])
  | Node children ->
    let remaining_values, children =
      Map.to_alist children ~key_order:`Increasing
      |> List.fold_map ~init:values ~f:(fun values (name, def) ->
        let #(child_values, remaining_values) =
          List.split_n values (General.length def)
        in
        let child = unflatten' child_values ~def ~sexp_of_value in
        remaining_values, (name, child))
    in
    (match remaining_values with
     | [] -> ()
     | _ ->
       raise_s
         [%message "Values remaining after unflattening" (remaining_values : value list)]);
    String.Map.of_alist_exn children |> node
;;

let unflatten values ~def = unflatten' values ~def ~sexp_of_value:[%sexp_of: Value0.t]
