open! Core
open! Ox
open! Fox_core
module T = Torch.Tensor
module Pytorch = Fox_torch.Pytorch
module Moe = Fox_nn.Moe

let%fox objective
  ~(logits : (Value.t[@shape [ batch; time; 4 ]]))
  ~(weight : (Value.t[@shape [ 4; inputs; outputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape []])
  =
  let ~weights, ~indices, ~balance = (Moe.top_k ~k:2 [@fox]) logits in
  let ~blocks, ~expert_ids, ~order =
    (Moe.dispatch ~experts:4 ~block_size:3 [@fox]) ~indices x
  in
  let y =
    (Moe.linear [@fox]) ~expert_ids ~weight blocks
    |> Value.silu
    |> (Moe.combine [@fox]) ~weights ~order
  in
  Value.add (Value.sum (Value.mul y y)) (Value.scale balance 0.3)
;;

(* Evaluate every expert independently of the sparse dispatch. Let libtorch handle
   differentiation of both the selected probabilities and the auxiliary loss. *)
let reference ~logits ~weight x =
  let leaf value =
    Value.to_tensor_exn value |> Pytorch.of_tensor |> T.set_requires_grad ~r:true
  in
  let logits = leaf logits in
  let weight = leaf weight in
  let x = leaf x in
  let dtype = T.kind x in
  let scores = T.softmax logits ~dim:2 ~dtype in
  let weights, index = T.topk scores ~dim:2 ~k:2 ~largest:true ~sorted:true in
  let scatter src = T.scatter_add (T.zeros_like scores) ~dim:2 ~index ~src in
  let output =
    T.einsum ~equation:"bti,eio->bteo" [ x; weight ] ~path:None
    |> T.silu
    |> T.mul (T.unsqueeze (scatter weights) ~dim:3)
    |> T.sum_dim_intlist ~dim:(Some [ 2 ]) ~keepdim:false ~dtype
  in
  let mean x = T.mean_dim x ~dim:(Some [ 1 ]) ~keepdim:false ~dtype in
  let balance =
    T.mul (mean (scatter (T.ones_like weights))) (mean scores)
    |> T.sum_dim_intlist ~dim:(Some [ 1 ]) ~keepdim:false ~dtype
    |> T.mean
    |> fun x -> T.mul_scalar x (Torch.Scalar.f (4. /. 2.))
  in
  let loss = T.(sum (output * output) + mul_scalar balance (Torch.Scalar.f 0.3)) in
  let gradients = T.run_backward [ loss ] [ logits; weight; x ] in
  List.map (loss :: gradients) ~f:(fun t -> T.contiguous t |> Pytorch.to_tensor)
;;

let%test_unit "sparse top-k and its gradients agree with dense PyTorch autograd" =
  let random = Random.State.make [| 117 |] in
  let tensor ~dims =
    Tensor.init Float ~dims ~f:(fun _ -> Random.State.float random 2. -. 1.)
    |> Value.of_tensor
  in
  let jit = Fox.jit ~result:`Host (Fox.grad_and_value objective) in
  List.iter [ 1; 3; 5; 3 ] ~f:(fun time ->
    let logits = tensor ~dims:[: 2; time; 4 :] in
    let weight = tensor ~dims:[: 4; 2; 3 :] in
    let x = tensor ~dims:[: 2; time; 2 :] in
    let expected = reference ~logits ~weight x in
    let check backend (~value, ~gradient:(~logits, ~weight, x)) =
      List.iter2_exn expected [ value; logits; weight; x ] ~f:(fun expected result ->
        let actual = Value.to_tensor_exn result in
        if not (Tensor.allclose expected actual)
        then
          raise_s [%message (backend : string) (expected : Tensor.t) (actual : Tensor.t)])
    in
    let f () = (Fox.grad_and_value objective [@fox]) ~logits ~weight x in
    check "eager" (eval ~f);
    check "torch" (Pytorch.handle ~f);
    check "jit" (jit ~logits ~weight x))
;;
