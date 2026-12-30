open! Core
open! Ox
open! Fox_core

let zeros dims = Tensor.Typed.create Float32 ~dims 0.s |> Value.of_typed_tensor

let gain width =
  Tensor.Typed.create Float32 ~dims:[: width :] 1.s |> Value.of_typed_tensor
;;

let weight ?(residuals = 1) ~inputs ~outputs rng =
  let std = 0.02 /. Float.sqrt (Float.of_int residuals) in
  Tensor.normal ~type_:Float32 ~std ~dims:[: inputs; outputs :] ~rng () |> Value.of_tensor
;;

let%fox linear
  ~(bf16 : (bool[@static]))
  ~(weight : (Value.t[@shape [ inputs; outputs ]]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ outputs ]])
  =
  match bf16 with
  | false -> (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight x
  | true ->
    (Fox_nn.linear ~precision:`Highest ~out_type:(T Float32) () [@fox])
      ~weight:(Value.cast weight Bfloat16)
      (Value.cast x Bfloat16)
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
    type t = Block.t iarray

    let tree_of_t blocks =
      Iarray.mapi blocks ~f:(fun i block -> Int.to_string i, Block.tree_of_t block)
      |> Iarray.to_list
      |> String.Map.of_alist_exn
      |> Value_tree.node
    ;;

    let t_of_tree tree =
      Iarray.init (Value_tree.num_children_exn tree) ~f:(fun i ->
        Value_tree.get_exn tree (Int.to_string i) |> Block.t_of_tree)
    ;;
  end

  include T

  let fox_spec = Fox.Spec.tree (module T)
end
