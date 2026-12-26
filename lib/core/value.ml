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

module Private = struct
  module Backend = struct
    type 'a t =
      { id : 'a Type_equal.Id.t
      ; shape : 'a @ local -> Shape.t
      ; download : 'a @ local -> Tensor.t
      }

    let create ~shape ~download =
      { id = Type_equal.Id.create ~name:"buffer" sexp_of_opaque; shape; download }
    ;;
  end

  type storage = Storage : 'a Backend.t * 'a * Shape.t -> storage

  let download (Storage (backend, buffer, shape)) =
    let tensor = backend.download buffer in
    if not (Shape.equal shape (Tensor.shape tensor))
    then invalid_arg "Fox: downloaded tensor shape or element type mismatch";
    tensor
  ;;

  let device =
    Type_equal.Id.create ~name:"Tensor" (fun t -> [%sexp_of: Tensor.t] (download t))
  ;;

  let of_buffer (backend : _ Backend.t) buffer =
    let shape = backend.shape buffer in
    Value0.create ~value:(Storage (backend, buffer, shape)) ~type_id:device ~shape
  ;;

  let storage t = coerce t ~type_id:device
  let is_device t = Option.is_some (storage t)

  let buffer (type a) (backend : a Backend.t) t : a option =
    match storage t with
    | None -> None
    | Some (Storage (actual, buffer, _)) ->
      (match Type_equal.Id.same_witness backend.id actual.id with
       | Some T -> Some buffer
       | None -> invalid_arg "Fox: incompatible device backend")
  ;;
end

let create ~value ~type_id ~shape =
  (* The existential [T] exposes its payload and type ID together. Repackaging a device
     payload could give the same owner a new identity or a different shape. *)
  if Type_equal.Id.same type_id Private.device
  then invalid_arg "Fox: cannot repackage a device buffer";
  Value0.create ~value ~type_id ~shape
;;

let to_tensor_exn t =
  match Private.storage t with
  | Some storage -> Private.download storage
  | None ->
    let (T type_) = type_ t in
    Tensor.T
      (coerce_exn t ~type_id:(Type.type_equal_id type_ |> Tensor.Typed.type_equal_id))
;;

let to_typed_tensor_exn expected t =
  let actual = type_ t in
  if not (Type.Packed.equal actual (T expected))
  then
    raise_s
      [%message
        "Value.to_typed_tensor_exn: type mismatch"
          (expected : _ Type.t)
          (actual : Type.Packed.t)];
  to_tensor_exn t |> Tensor.to_typed_exn expected
;;

let of_float ?type_ x = Tensor.of_float ?type_ x |> of_tensor
let of_float32 x = Tensor.of_lit Float32 x |> of_tensor

let scalar_exn expected t =
  let dims = dims t in
  if not (Iarray.is_empty dims)
  then raise_s [%message "Value: expected a scalar" (dims : int iarray)];
  to_typed_tensor_exn expected t |> Tensor.Typed.item
;;

let to_float32_exn t = scalar_exn Float32 t

let to_float_exn t =
  match Type.Packed.float_exn (type_ t) with
  | Float -> scalar_exn Float t
  | Float32 -> to_float32_exn t |> Float32.to_float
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
