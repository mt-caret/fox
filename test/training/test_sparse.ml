open! Core
open! Fox_core
open! Expect_test_helpers_core
module Sparse = Fox_loss.Sparse

let logits =
  Value.of_tensor
    (Tensor.of_list2_exn Float [ [ 1000.; 1000. ]; [ 0.; -1000. ]; [ 4.; 1. ] ])
;;

let%expect_test "without ignore_index every row counts, including repeated targets" =
  let targets = Value.indices [: 0; 0; 1 :] in
  let loss = Fox.jit ~result:`Host (Sparse.cross_entropy ()) in
  let accuracy = Fox.jit ~result:`Host (Sparse.accuracy ()) in
  let loss = loss ~targets logits |> Value.to_float_exn in
  let accuracy = accuracy ~targets logits |> Value.to_float_exn in
  let gradient =
    eval ~f:(fun () -> grad' ~x:logits ~f:((Sparse.cross_entropy () [@fox]) ~targets))
  in
  let round = Float.round_decimal ~decimal_digits:11 in
  let gradient =
    Tensor.Typed.map Float (Value.to_typed_tensor_exn Float gradient) ~f:round
  in
  print_s
    [%message
      ""
        ~loss:(round loss : float)
        ~accuracy:(round accuracy : float)
        (gradient : float Tensor.Typed.t)];
  [%expect
    {|
    ((loss     1.24724484404)
     (accuracy 0.66666666667)
     (gradient (
       (-0.16666666667 0.16666666667)
       (0              0)
       (0.31752470894  -0.31752470894))))
    |}]
;;

let%expect_test "sparse cross-entropy and its gradient match dense masked targets" =
  let dense =
    Value.of_tensor (Tensor.of_list2_exn Float [ [ 0.; 1. ]; [ 1.; 0. ]; [ 0.; 0. ] ])
  in
  let targets = Value.indices [: 1; 0; -1 :] in
  let f (x, targets) =
    grad_and_value' ~f:((Sparse.cross_entropy ~ignore_index:(-1) () [@fox]) ~targets) ~x
  in
  let compiled =
    Fox_jit.jit (module Value.Tuple2) (module Value.With_gradient) ~f ~result:`Host ()
    |> Staged.unstage
  in
  let ~value:expected, ~gradient:grad =
    eval ~f:(fun () ->
      grad_and_value' ~x:logits ~f:((Fox_loss.cross_entropy [@fox]) ~targets:dense))
  in
  List.iter
    [ eval ~f:(fun () -> f (logits, targets)); compiled (logits, targets) ]
    ~f:(fun (~value:loss, ~gradient) ->
      require (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn loss));
      require (Tensor.allclose (Value.to_tensor_exn grad) (Value.to_tensor_exn gradient)));
  let ~value:zero, ~gradient = compiled (logits, Value.indices [: -1; -1; -1 :]) in
  print_s [%message "" ~all_ignored:(zero : Value.t) (gradient : Value.t)];
  require_does_raise (fun () -> compiled (logits, Value.indices [: 1; 2; 0 :]));
  [%expect
    {|
    ((all_ignored (Tensor 0 Float))
     (gradient (
       Tensor
       ((0 0)
        (0 0)
        (0 0))
       (dims (3 2))
       (type_ Float))))
    (Invalid_argument "Fox: index out of bounds")
    |}]
;;

let%expect_test "accuracy stays on device and breaks ties by the lowest class ID" =
  let run = Fox.jit (Sparse.accuracy ~ignore_index:(-1) ()) in
  let result = run ~targets:(Value.indices [: 0; 1; -1 :]) logits in
  let on_device = Fox_jit.is_device result in
  print_s [%message (on_device : bool) (result : Value.t)];
  [%expect {| ((on_device true) (result (Tensor 0.5 Float))) |}];
  Fox_jit.release result
;;

let%expect_test "Bfloat16 accuracy keeps an odd mask count above 256 until division" =
  let targets =
    Value.indices
      (Iarray.init 258 ~f:(function
        | 0 -> -1
        | 1 -> 1
        | _ -> 0))
  in
  let logits =
    Tensor.Typed.create Bfloat16 ~dims:[: 258; 2 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  let accuracy = Sparse.accuracy ~ignore_index:(-1) () in
  let run = Fox.jit ~result:`Host accuracy in
  let eager = eval ~f:(fun () -> (accuracy [@fox]) ~targets logits) in
  let jit = run ~targets logits in
  print_s [%message (eager : Value.t) (jit : Value.t)];
  [%expect
    {|
    ((eager (Tensor 0.99609375 Bfloat16))
     (jit   (Tensor 0.99609375 Bfloat16)))
    |}]
;;
