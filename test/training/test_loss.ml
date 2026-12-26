open! Core
open! Fox_core

let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let%test_unit "binary cross-entropy has a stable value and derivative at zero and \
               extremes"
  =
  let targets = vector [ 1.; 0.; 1.; 0. ] in
  let x = vector [ -1000.; 1000.; 0.; 0. ] in
  let f x = grad_and_value' ~x ~f:(Fox_loss.binary_cross_entropy ~targets) in
  let run =
    Fox_jit.jit (module Value) (module Value.Tuple2) ~f ~result:`Host () |> Staged.unstage
  in
  List.iter
    [ eval ~f:(fun () -> f x); run x ]
    ~f:(fun (loss, grad) ->
      assert (Float.(abs (Value.to_float_exn loss - (500. + (log 2. / 2.))) < 1e-9));
      let expected = Tensor.of_list Float [ -0.25; 0.25; -0.125; 0.125 ] in
      assert (Tensor.allclose (Value.to_tensor_exn grad) expected))
;;

let%test_unit "mean squared error is reduced over every element" =
  let x = vector [ 1.; 3. ] in
  let targets = vector [ 2.; 1. ] in
  let loss, grad = eval ~f:(fun () -> grad_and_value' ~x ~f:(Fox_loss.mse ~targets)) in
  [%test_eq: float] (Value.to_float_exn loss) 2.5;
  assert (Tensor.allclose (Value.to_tensor_exn grad) (Tensor.of_list Float [ -1.; 2. ]))
;;
