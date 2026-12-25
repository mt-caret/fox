open! Core

module T = struct
  include Value0

  let tree_of_t t = Value_tree.of_value t
  let t_of_tree tree = Value_tree.to_value_exn tree
end

include T

let tree_def ~dims = Value_tree.Def.leaf ~dims

let of_typed_tensor (type a) (tensor : a Tensor.Typed.t) =
  let type_id =
    Tensor.Typed.type_ tensor |> Type.type_equal_id |> Tensor.Typed.type_equal_id
  in
  create ~value:tensor ~type_id ~shape:(Tensor.Typed.shape tensor)
;;

let of_tensor (Tensor.T tensor) = of_typed_tensor tensor
let indices values = of_tensor (Tensor.indices values)

let to_typed_tensor_exn type_ t =
  coerce_exn t ~type_id:(Type.type_equal_id type_ |> Tensor.Typed.type_equal_id)
;;

let to_tensor_exn t =
  let (T type_) = shape t |> Shape.type_ in
  Tensor.T
    (coerce_exn t ~type_id:(Type.type_equal_id type_ |> Tensor.Typed.type_equal_id))
;;

let of_float ?(type_ : float Type.t = Float) x =
  of_typed_tensor (Tensor.Typed.of_lit type_ x)
;;

let to_float_exn t =
  to_typed_tensor_exn (Type.Packed.float_exn (type_ t)) t |> Tensor.Typed.item
;;

let to_string t = [%sexp_of: t] t |> Sexp.to_string

include Op.Make_operators (struct
    type nonrec t = t [@@deriving sexp_of]

    let of_float ~type_ x = of_float ~type_ x
    let eval op = Effect.perform (Fox_effect.Op op)
    let shape = shape
  end)

module Tuple2 = struct
  include Treeable.Tuple2 (T) (T)

  let tree_def ~dims1 ~dims2 =
    tree_of_t
      ( of_typed_tensor (Tensor.Typed.zeros ~dims:dims1)
      , of_typed_tensor (Tensor.Typed.zeros ~dims:dims2) )
    |> Value_tree.to_def
  ;;
end
