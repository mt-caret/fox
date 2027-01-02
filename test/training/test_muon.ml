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

let%expect_test "Muon requires the learning rate to match its Float32 state" =
  let update = Fox_optim.Muon.update ~momentum:0.5 ~weight_decay:0. in
  let zeros =
    Tensor.init Float32 ~dims:[: 1; 1; 1 :] ~f:(fun _ -> 0.s) |> Value.of_tensor
  in
  Expect_test_helpers_core.require_does_raise (fun () ->
    Fox.jit
      ~result:`Host
      update
      ~learning_rate:(Value.of_float 0.25)
      ~weights:zeros
      ~velocity:zeros
      ~gradients:zeros);
  [%expect {| (Invalid_argument "Fox_optim.Muon: expected Float32 inputs") |}]
;;

let%expect_test "NorMuon keeps zero gradients finite and adjusts the long dimension" =
  let show ~orthogonalization ~rows ~columns =
    let update =
      Fox_optim.Muon.normuon
        ~orthogonalization
        ~momentum:0.5
        ~beta2:0.5
        ~weight_decay:0.125
    in
    let tensor values ~dims =
      Tensor.of_list Float32 values |> Tensor.reshape ~dims |> Value.of_tensor
    in
    let dims = [: 2; rows; columns :] in
    let weights = tensor [ 2.s; -2.s; 4.s; -4.s; 0.s; 0.s; 0.s; 0.s ] ~dims in
    let gradients = tensor [ 0.s; 0.s; 0.s; 0.s; 1.s; 1.s; 1.s; 1.s ] ~dims in
    let velocity = tensor (List.init 8 ~f:(fun _ -> 0.s)) ~dims in
    let second_moment =
      tensor [ 0.s; 0.s; 0.s; 0.s; 0.s; 1.s; 4.s; 0.s ] ~dims:[: 2; 4 :]
    in
    let learning_rate = Value.of_float32 0.25s in
    let ~weights, ~velocity, ~second_moment =
      eval ~f:(fun () ->
        (update [@fox]) ~learning_rate ~weights ~velocity ~gradients ~second_moment)
    in
    let values x =
      let tensor = Value.to_tensor_exn x |> Tensor.reshape ~dims:[: 8 :] in
      List.init 8 ~f:(fun i -> Tensor.get_exn Float32 tensor [: i :] |> Float32.to_float)
    in
    let weights = values weights in
    let velocity = values velocity in
    let second_moment = values second_moment in
    print_s
      [%message
        (weights : float list) (velocity : float list) (second_moment : float list)]
  in
  show ~orthogonalization:Newton_schulz ~rows:4 ~columns:1;
  [%expect
    {|
    ((weights
      (1.9375 -1.9375 3.875 -3.875 -0.3046875 -0.21484375 -0.1357421875
       -0.3046875))
     (velocity (0 0 0 0 0.5 0.5 0.5 0.5))
     (second_moment (0 0 0 0 0.5 1 2.5 0.5)))
    |}];
  show ~orthogonalization:Newton_schulz ~rows:1 ~columns:4;
  [%expect
    {|
    ((weights
      (1.9375 -1.9375 3.875 -3.875 -0.166015625 -0.07470703125 -0.04052734375
       -0.166015625))
     (velocity (0 0 0 0 0.5 0.5 0.5 0.5))
     (second_moment (0 0 0 0 0.125 0.625 2.125 0.125)))
    |}];
  show ~orthogonalization:Polar_express ~rows:1 ~columns:4;
  [%expect
    {|
    ((weights
      (1.9375 -1.9375 3.875 -3.875 -0.1455078125 -0.0576171875 -0.03076171875
       -0.1455078125))
     (velocity (0 0 0 0 0.5 0.5 0.5 0.5))
     (second_moment
      (0 0 0 0 0.09326171875 0.59326171875 2.09326171875 0.09326171875)))
    |}]
;;

let%expect_test "a square matrix keeps one moment per row across updates" =
  let step =
    Fox_optim.Muon.normuon
      ~orthogonalization:Newton_schulz
      ~momentum:0.
      ~beta2:0.5
      ~weight_decay:0.
  in
  let run = Fox.jit ~result:`Host step in
  let matrix xs =
    Tensor.of_list Float32 xs |> Tensor.reshape ~dims:[: 1; 2; 2 :] |> Value.of_tensor
  in
  let update ~weights ~velocity ~second_moment ~gradients =
    let learning_rate = Value.of_float32 0.25s in
    let ~weights, ~velocity, ~second_moment =
      run ~learning_rate ~weights ~velocity ~gradients ~second_moment
    in
    print_s [%message (weights : Value.t) (second_moment : Value.t)];
    ~weights, ~velocity, ~second_moment
  in
  let zero = matrix [ 0.s; 0.s; 0.s; 0.s ] in
  let moments = Tensor.of_list2_exn Float32 [ [ 0.s; 0.s ] ] |> Value.of_tensor in
  let ~weights, ~velocity, ~second_moment =
    update
      ~weights:zero
      ~velocity:zero
      ~second_moment:moments
      ~gradients:(matrix [ 0.s; 1.s; 0.s; 0.s ])
  in
  [%expect
    {|
    ((weights (Tensor (((0 -0.25) (0 0))) (dims (1 2 2)) (type_ Float32)))
     (second_moment (Tensor ((0.25 0)) (dims (1 2)) (type_ Float32))))
    |}];
  let ~weights:_, ~velocity:_, ~second_moment:_ =
    update ~weights ~velocity ~second_moment ~gradients:(matrix [ 0.s; 0.s; 1.s; 0.s ])
  in
  [%expect
    {|
    ((weights (Tensor (((0 -0.25) (-0.25 0))) (dims (1 2 2)) (type_ Float32)))
     (second_moment (Tensor ((0.125 0.25)) (dims (1 2)) (type_ Float32))))
    |}]
;;
