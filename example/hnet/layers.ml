open! Core
open! Ox
open! Fox_core

type products =
  | Float32
  | Bfloat16_inputs
  | Bfloat16_products
  | Bfloat16_mixed_ssd
[@@deriving sexp_of]

let zeros dims = Tensor.Typed.create Float32 ~dims 0.s |> Value.of_typed_tensor

let gain width =
  Tensor.Typed.create Float32 ~dims:[: width :] 1.s |> Value.of_typed_tensor
;;

let weight ?(residuals = 1) ~inputs ~outputs rng =
  let std = 0.02 /. Float.sqrt (Float.of_int residuals) in
  Tensor.normal ~type_:Float32 ~std ~dims:[: inputs; outputs :] ~rng () |> Value.of_tensor
;;

let%fox linear
  ~(products : (products[@static]))
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  match products with
  | Float32 -> (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight x
  | Bfloat16_inputs ->
    (Fox_nn.linear ~precision:`Highest ~out_type:(T Float32) () [@fox])
      ~weight:(Value.cast weight Bfloat16)
      (Value.cast x Bfloat16)
  | Bfloat16_products | Bfloat16_mixed_ssd ->
    (* Cast after the dot so its transpose also uses Bfloat16 operands. *)
    (Fox_nn.linear ~precision:`Highest () [@fox])
      ~weight:(Value.cast weight Bfloat16)
      (Value.cast x Bfloat16)
    |> fun y -> Value.cast y Float32
;;

let%fox norm
  ~(weight : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  (Fox_nn.rms_norm ~eps:1e-5 () [@fox]) ~weight x
;;

module Stack (Block : Treeable.S) = struct
  module T = struct
    type t = Value_tree.t

    let tree_of_t = Fn.id
    let t_of_tree = Fn.id
  end

  include T

  let fox_spec = Fox.Spec.tree (module T)

  (* A stack has a single tensor for each named parameter. Join the leading rows along the
     first axis, so that the decay policy still distinguishes matrices from vectors. Only
     the initial host parameters are concatenated. *)
  let create blocks =
    let trees = Iarray.map blocks ~f:Block.tree_of_t |> Iarray.to_list in
    match trees with
    | [] -> Value_tree.node String.Map.empty
    | [ only ] -> only
    | first :: rest ->
      let def = Value_tree.to_def first in
      List.iter rest ~f:(fun tree ->
        if Value_tree.Def.compare def (Value_tree.to_def tree) <> 0
        then invalid_arg "H-Net: incompatible layers in a stack");
      let def =
        Value_tree.Def.map def ~f:(fun shape ->
          let dims = shape.dims in
          { shape with dims = Iarray.set dims 0 (dims.:(0) * Iarray.length blocks) })
      in
      List.map trees ~f:Value_tree.flatten
      |> List.transpose_exn
      |> List.map ~f:(fun values ->
        List.map values ~f:Value.to_tensor_exn
        |> Nonempty_list.of_list_exn
        |> Tensor.concat ~dim:0
        |> Value.of_tensor)
      |> Value_tree.unflatten ~def
  ;;

  let is_empty stack = Value_tree.num_children_exn stack = 0

  let fold stack ~layers ~init ~f =
    if is_empty stack
    then init
    else if layers = 1
    then f init (Block.t_of_tree stack)
    else (
      if layers < 1 then invalid_arg "H-Net: expected a positive layer count";
      let rec loop i x =
        if i = layers
        then x
        else (
          let tree =
            Value_tree.map stack ~f:(fun v ->
              let total = (Value.dims v).:(0) in
              if total % layers <> 0
              then
                raise_s
                  [%message "Unequal H-Net layer sizes" (total : int) (layers : int)];
              let rows = total / layers in
              Value.slice v ~dim:0 ~start:(rows * i) ~stop:(rows * (i + 1)))
          in
          loop (i + 1) (f x (Block.t_of_tree tree)))
      in
      loop 0 init)
  ;;
end
