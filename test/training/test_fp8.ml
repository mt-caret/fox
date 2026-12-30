open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let bf16 ~dims xs =
  Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float)
  |> Tensor.reshape ~dims
  |> Value.of_tensor
;;

let features = bf16 ~dims:[: 1; 2; 2 :] [ 1.0625; 0.; 0.; -1.1875 ]
let weight = bf16 ~dims:[: 2; 1 :] [ 1.1875; -1.0625 ]
let bias = bf16 ~dims:[: 1 :] [ 0.25 ]
let print_value value = print_s [%sexp (value : Value.t)]

let%expect_test "scaled FP8 projections use the rounded opposite operand in each \
                 derivative"
  =
  let layer = Fox_nn.fp8_linear ~input_scale:8. ~weight_scale:16. () in
  let%fox project (x : (Value.t[@shape [ 1; 2; 2 ]])) : (Value.t[@shape [ 1; 2; 1 ]]) =
    (layer [@fox]) ~weight ~bias x
  in
  print_value (eval ~f:(fun () -> (project [@fox]) features));
  [%expect
    {|
    (Tensor
      ((
        (1.5)
        (1.5)))
      (dims (1 2 1))
      (type_ Bfloat16))
    |}];
  let tangents = bf16 ~dims:(Value.dims features) [ 1.; 1.; 1.; 1. ] in
  let ~value, ~tangent = Fox.jit ~result:`Host (Fox.jvp project) features ~tangents in
  print_s [%message (value : Value.t) (tangent : Value.t)];
  [%expect
    {|
    ((value (
       Tensor
       ((
         (1.5)
         (1.5)))
       (dims (1 2 1))
       (type_ Bfloat16)))
     (tangent (
       Tensor
       ((
         (0.25)
         (0.25)))
       (dims (1 2 1))
       (type_ Bfloat16))))
    |}];
  let%fox objective
    ~(weight : (Value.t[@shape [ 2; 1 ]]))
    ~(bias : (Value.t[@shape [ 1 ]]))
    (x : (Value.t[@shape [ 1; 2; 2 ]]))
    : (Value.t[@shape []])
    =
    Value.sum ((layer [@fox]) ~weight ~bias x)
  in
  let ~weight:dw, ~bias:db, dx =
    Fox.jit ~result:`Host (Fox.grad objective) ~weight ~bias features
  in
  print_s [%message (dw : Value.t) (db : Value.t) (dx : Value.t)];
  [%expect
    {|
    ((dw (
       Tensor
       ((1)
        (-1.25))
       (dims (2 1))
       (type_ Bfloat16)))
     (db (Tensor (2) (dims (1)) (type_ Bfloat16)))
     (dx (
       Tensor
       ((
         (1.25 -1)
         (1.25 -1)))
       (dims (1 2 2))
       (type_ Bfloat16))))
    |}]
;;

let%expect_test "straight-through derivatives cross saturation and survive higher AD" =
  let%fox objective (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let x = Value.reshape x ~dims:[: 1; 1 :] in
    let layer = Fox_nn.fp8_linear ~input_scale:512. ~weight_scale:1. () in
    Value.sum ((layer [@fox]) ?bias:None ~weight:x x)
  in
  let x = bf16 ~dims:[::] [ 1.0625 ] in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) x in
  print_s [%message (value : Value.t) (gradient : Value.t)];
  [%expect
    {|
    ((value    (Tensor 0.875 Bfloat16))
     (gradient (Tensor 1.875 Bfloat16)))
    |}];
  print_value (Fox.jit ~result:`Host (Fox.grad (Fox.grad objective)) x);
  [%expect {| (Tensor 2 Bfloat16) |}]
;;

let%expect_test "scales must be invertible in Float32" =
  let invalid ~input_scale ~weight_scale =
    require_does_raise (fun () ->
      let layer = Fox_nn.fp8_linear ~input_scale ~weight_scale () in
      eval ~f:(fun () -> (layer [@fox]) ~weight ~bias features))
  in
  invalid ~input_scale:1e-40 ~weight_scale:1.;
  [%expect
    {|
    (Invalid_argument
     "Fox_nn.fp8_linear: input_scale and its reciprocal must be positive finite Float32 values")
    |}];
  invalid ~input_scale:1. ~weight_scale:Float.nan;
  [%expect
    {|
    (Invalid_argument
     "Fox_nn.fp8_linear: weight_scale and its reciprocal must be positive finite Float32 values")
    |}]
;;
