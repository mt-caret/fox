open! Core
open! Fox_core

let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let matrix xs = Value.of_tensor (Tensor.of_list2_exn Float xs)

let check actual expected =
  assert (Tensor.allclose (Value.to_tensor_exn actual) (Value.to_tensor_exn expected))
;;

let%test_unit "a tied embedding matrix receives gradients from repeated row lookups" =
  let weight = matrix [ [ 0.; 1. ]; [ 2.; 3. ] ] in
  let indices = Value.indices [: 0; 1; 0 :] in
  let gradient =
    eval ~f:(fun () ->
      grad' ~x:weight ~f:(fun weight -> Fox_nn.embedding ~weight indices |> Value.sum))
  in
  check gradient (matrix [ [ 2.; 2. ]; [ 1.; 1. ] ])
;;

let%test_unit "causal attention shares a mask but respects per-head values" =
  let dims = [: 1; 2; 2; 1 :] in
  let query = Value.of_tensor (Tensor.zeros ~dims) in
  let f value =
    Fox_nn.scaled_dot_product_attention ~causal:true ~query ~key:query ~value ()
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let reshape xs = Tensor.reshape (Tensor.of_list Float xs) ~dims |> Value.of_tensor in
  let x = reshape [ 2.; 4.; -5.; 1. ] in
  let expected = reshape [ 2.; 3.; -5.; -2. ] in
  check (eval ~f:(fun () -> f x)) expected;
  check (run x) expected
;;

let%test_unit "linear, layer norm and ReLU validate their feature dimensions" =
  let x = vector [ 2.; 4. ] in
  let invalid f = assert (Exn.does_raise (fun () -> eval ~f)) in
  invalid (fun () -> Fox_nn.linear ~weight:x x);
  invalid (fun () -> Fox_nn.layer_norm ~bias:(vector [ 1. ]) x);
  let gradient =
    eval ~f:(fun () ->
      grad' ~x:(vector [ -1.; 0.; 1. ]) ~f:(fun x -> Fox_nn.relu x |> Value.sum))
  in
  check gradient (vector [ 0.; 0.; 1. ])
;;
