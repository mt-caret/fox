open! Core
open! Ox
open! Fox_core

let%expect_test "Muon treats each matrix independently and corrects for fan-out" =
  let update = Fox_optim.Muon.update ~momentum:0.5 ~weight_decay:0.125 in
  let run = Fox.jit ~result:`Host update in
  let show ~rows ~columns =
    let tensor values =
      Tensor.of_list Float32 values
      |> Tensor.reshape ~dims:[: 2; rows; columns :]
      |> Value.of_tensor
    in
    let weights = tensor [ 2.s; -2.s; 4.s; -4.s; 0.s; 0.s; 0.s; 0.s ] in
    let gradients = tensor [ 0.s; 0.s; 0.s; 0.s; 4.s; 0.s; 0.s; -2.s ] in
    let velocity = tensor [ 0.s; 0.s; 0.s; 0.s; 0.s; 0.s; 0.s; 2.s ] in
    let learning_rate = Value.of_float32 0.25s in
    let ~weights, ~velocity = run ~learning_rate ~weights ~velocity ~gradients in
    let values x =
      let tensor = Value.to_tensor_exn x |> Tensor.reshape ~dims:[: 8 :] in
      List.init 8 ~f:(fun i -> Tensor.get_exn Float32 tensor [: i :] |> Float32.to_float)
    in
    let weights = values weights in
    let velocity = values velocity in
    print_s [%message (weights : float list) (velocity : float list)]
  in
  show ~rows:2 ~columns:2;
  [%expect
    {|
    ((weights (1.9375 -1.9375 3.875 -3.875 -0.26171875 0 0 0.228515625))
     (velocity (0 0 0 0 2 0 0 0)))
    |}];
  show ~rows:4 ~columns:1;
  [%expect
    {|
    ((weights (1.9375 -1.9375 3.875 -3.875 -0.40625 0 0 0.1357421875))
     (velocity (0 0 0 0 2 0 0 0)))
    |}];
  show ~rows:1 ~columns:4;
  [%expect
    {|
    ((weights (1.9375 -1.9375 3.875 -3.875 -0.203125 0 0 0.06787109375))
     (velocity (0 0 0 0 2 0 0 0)))
    |}]
;;
