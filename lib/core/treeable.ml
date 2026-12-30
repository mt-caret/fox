open! Core
include Treeable_intf

module Conv (Treeable : S) (Conv : Conv_arg with type treeable := Treeable.t) :
  S with type t := Conv.t = struct
  include Conv

  let tree_of_t t = to_treeable t |> Treeable.tree_of_t
  let t_of_tree tree = Treeable.t_of_tree tree |> of_treeable
end

module Of_typed_fields (T : Of_typed_fields_arg) : S with type t := T.t = struct
  include T

  let tree_of_t t =
    List.map Typed_field.Packed.all ~f:(fun { f = T field } ->
      let name = Typed_field.name field in
      let to_tree, _ = field_treeable field in
      let tree = Typed_field.get field t |> to_tree in
      name, tree)
    |> String.Map.of_alist_exn
    |> Value_tree.node
  ;;

  let t_of_tree (tree : Value_tree.t) =
    Typed_field.create
      { f =
          (fun (type a) (local_ (field : a Typed_field.t)) ->
            let name = Typed_field.name field in
            let _, (module T) = field_treeable field in
            T.t_of_tree (Value_tree.get_exn tree name))
      }
  ;;
end

module Unit = struct
  type t = unit

  let empty = Value_tree.node String.Map.empty
  let tree_of_t () = empty

  let t_of_tree tree =
    if Value_tree.num_children_exn tree <> 0
    then raise_s [%message "Expected an empty node for unit" (tree : Value_tree.t)]
  ;;
end

module Option (T : S) : S with type t = T.t option = struct
  type t = T.t option

  let tree_of_t t = Value_tree.of_option (Option.map t ~f:T.tree_of_t)
  let t_of_tree tree = Option.map (Value_tree.to_option_exn tree) ~f:T.t_of_tree
end

module Tuple2 (A : S) (B : S) : S with type t = A.t * B.t = struct
  type t = A.t * B.t

  let tree_of_t (a, b) = Value_tree.pair (A.tree_of_t a) (B.tree_of_t b)

  let t_of_tree tree =
    ( A.t_of_tree (Value_tree.get_exn tree "fst")
    , B.t_of_tree (Value_tree.get_exn tree "snd") )
  ;;
end
