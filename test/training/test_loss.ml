open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let%expect_test "dense cross-entropy normalizes soft targets and differentiates tied \
                 logits"
  =
  let targets = vector [ 1.; 3. ] in
  let logits = vector [ 1000.; 1000. ] in
  let loss = Fox.jit ~result:`Host Fox_loss.cross_entropy in
  let actual = loss ~targets logits |> Value.to_float_exn in
  let gradient =
    eval ~f:(fun () -> grad' ~x:logits ~f:((Fox_loss.cross_entropy [@fox]) ~targets))
  in
  print_s
    [%message
      ""
        ~loss:(Float.round_decimal ~decimal_digits:11 actual : float)
        (gradient : Value.t)];
  [%expect
    {|
    ((loss 0.69314718056)
     (gradient (Tensor (0.25 -0.25) (dims (2)) (type_ Float))))
    |}]
;;

let%expect_test "binary cross-entropy has a stable value and derivative at zero and \
                 extremes"
  =
  let targets = vector [ 1.; 0.; 1.; 0. ] in
  let x = vector [ -1000.; 1000.; 0.; 0. ] in
  let f x = grad_and_value' ~x ~f:((Fox_loss.binary_cross_entropy [@fox]) ~targets) in
  let run =
    Fox_jit.jit (module Value) (module Value.With_gradient) ~f ~result:`Host ()
    |> Staged.unstage
  in
  let ~value, ~gradient = run x in
  let ~value:expected, ~gradient:derivative = eval ~f:(fun () -> f x) in
  require (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn value));
  require
    (Tensor.allclose (Value.to_tensor_exn derivative) (Value.to_tensor_exn gradient));
  let loss = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:10 in
  print_s [%message (loss : float) (gradient : Value.t)];
  [%expect
    {|
    ((loss 500.3465735903)
     (gradient (Tensor (-0.25 0.25 -0.125 0.125) (dims (4)) (type_ Float))))
    |}]
;;

let%expect_test "mean squared error is reduced over every element" =
  let x = vector [ 1.; 3. ] in
  let targets = vector [ 2.; 1. ] in
  let ~value:loss, ~gradient:grad =
    eval ~f:(fun () -> grad_and_value' ~x ~f:((Fox_loss.mse [@fox]) ~targets))
  in
  print_s [%message (loss : Value.t) ~gradient:(grad : Value.t)];
  [%expect
    {|
    ((loss (Tensor 2.5 Float))
     (gradient (Tensor (-1 2) (dims (2)) (type_ Float))))
    |}]
;;

let%expect_test "the online loss soft cap stays bounded past Float32 square overflow" =
  let x =
    [ -1e30; -20.; 0.; 20.; 1e30 ]
    |> List.map ~f:Bfloat16.of_float
    |> Tensor.of_list Bfloat16
    |> Value.of_tensor
  in
  let cap = Fox_loss.Sparse.soft_cap ~limit:15. in
  let%fox total (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    Value.cast ((cap [@fox]) x) Float32 |> Value.sum
  in
  let%fox slopes (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    Value.cast ((Fox.grad total [@fox]) x) Float32 |> Value.sum
  in
  let show y = print_s [%sexp (Value.to_tensor_exn y : Tensor.t)] in
  show (Fox.jit ~result:`Host cap x);
  [%expect {| (-15 -12 0 12 15) |}];
  let tangents =
    Tensor.Typed.create Bfloat16 ~dims:(Value.dims x) (Bfloat16.of_float 2.)
    |> Value.of_typed_tensor
  in
  let ~value:_, ~tangent = Fox.jit ~result:`Host (Fox.jvp cap) x ~tangents in
  show tangent;
  [%expect {| (0 0.431640625 2 0.431640625 0) |}];
  show (Fox.jit ~result:`Host (Fox.grad total) x);
  [%expect {| (0 0.215820312 1 0.215820312 0) |}];
  show (Fox.jit ~result:`Host (Fox.grad slopes) x);
  [%expect {| (0 0.0207519531 -0 -0.0207519531 -0) |}]
;;

let%expect_test "weighted labels can repeat within a row and need not sum to one" =
  let targets =
    Tensor.indices [: 0; 2; 0; 1; 1; 2 :]
    |> Tensor.reshape ~dims:[: 2; 3 :]
    |> Value.of_tensor
  in
  let weights =
    Tensor.of_list2_exn Float32 [ [ 1.s; 0.5s; 0.25s ]; [ 1.s; 0.5s; 0.s ] ]
    |> Value.of_tensor
  in
  let%fox objective (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
    (Fox_loss.Sparse.weighted_cross_entropy () [@fox]) ~targets ~weights x
  in
  let x = Tensor.init Float32 ~dims:[: 2; 3 :] ~f:(fun _ -> 0.s) |> Value.of_tensor in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) x in
  print_s [%sexp (Value.to_float_exn value : float)];
  [%expect {| 1.7852450609207153 |}];
  print_s [%sexp (Value.to_tensor_exn gradient : Tensor.t)];
  [%expect
    {|
    ((-0.333333343 0.291666657 0.0416666493)
     (0.249999985  -0.5        0.249999985))
    |}]
;;
