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

let%expect_test "E5M2 rounding alone has a zero derivative" =
  let%fox objective (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    Value.sum (Value.round_e5m2 x)
  in
  let x = Tensor.of_list Float32 [ 0.25s; 1.125s; 60_000.s ] |> Value.of_tensor in
  let ~value, ~tangent = Fox.jit ~result:`Host (Fox.jvp objective) x ~tangents:x in
  print_s [%message (value : Value.t) (tangent : Value.t)];
  [%expect
    {|
    ((value   (Tensor 57345.25 Float32))
     (tangent (Tensor 0        Float32)))
    |}];
  print_value (Fox.jit ~result:`Host (Fox.grad objective) x);
  [%expect {| (Tensor (0 0 0) (dims (3)) (type_ Float32)) |}]
;;

let%expect_test "E5M2 trades one cotangent fraction bit for a wider range" =
  let x = bf16 ~dims:[: 1; 1 :] [ 1. ] in
  let weight = bf16 ~dims:[: 1; 3 :] [ 1.; 0.; 0. ] in
  let bias = bf16 ~dims:[: 3 :] [ 0.; 0.; 0. ] in
  let upstream = bf16 ~dims:[: 1; 3 :] [ 1.125; 512.; 8192. ] in
  let objective gradient_format =
    let layer =
      Fox_nn.fp8_linear
        ~input_scale:8.
        ~weight_scale:16.
        ~gradient_scale:8.
        ~gradient_format
        ()
    in
    let%fox objective
      ~(weight : (Value.t[@shape [ 1; 3 ]]))
      ~(bias : (Value.t[@shape [ 3 ]]))
      (x : (Value.t[@shape [ 1; 1 ]]))
      : (Value.t[@shape []])
      =
      let y = (layer [@fox]) ~weight ~bias x in
      Value.sum (Value.mul upstream y)
    in
    objective
  in
  let show (~weight:dw, ~bias:db, dx) =
    let tensor = Value.to_tensor_exn in
    print_s
      [%message
        ""
          ~dw:(tensor dw : Tensor.t)
          ~db:(tensor db : Tensor.t)
          ~dx:(tensor dx : Tensor.t)]
  in
  show (Fox.jit ~result:`Host (Fox.grad (objective `E4m3fn)) ~weight ~bias x);
  [%expect {| ((dw ((1.125 56 56))) (db (1.125 512 8192)) (dx ((1.125)))) |}];
  let mixed = objective `E5m2 in
  show (eval ~f:(fun () -> (Fox.grad mixed [@fox]) ~weight ~bias x));
  [%expect {| ((dw ((1 512 7168))) (db (1.125 512 8192)) (dx ((1)))) |}];
  show (Fox.jit ~result:`Host (Fox.grad (Fox.remat mixed)) ~weight ~bias x);
  [%expect {| ((dw ((1 512 7168))) (db (1.125 512 8192)) (dx ((1)))) |}];
  let layer =
    Fox_nn.fp8_linear ~input_scale:8. ~weight_scale:16. ~gradient_format:`E5m2 ()
  in
  require_does_raise (fun () -> eval ~f:(fun () -> (layer [@fox]) ~weight ~bias x));
  [%expect
    {|
    (Invalid_argument
     "Fox_nn.fp8_linear: gradient_format requires gradient_scale")
    |}]
;;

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

let compressed = Fox_nn.fp8_linear ~input_scale:8. ~weight_scale:16. ~gradient_scale:8. ()

let%expect_test "round the product cotangent, preserving the full bias contribution" =
  let%fox objective
    ~(weight : (Value.t[@shape [ 2; 1 ]]))
    ~(bias : (Value.t[@shape [ 1 ]]))
    (x : (Value.t[@shape [ 1; 2; 2 ]]))
    : (Value.t[@shape []])
    =
    let y = (compressed [@fox]) ~weight ~bias x in
    Value.scale (Value.sum y) 1.0625
  in
  let show (~weight:dw, ~bias:db, dx) =
    let tensor = Value.to_tensor_exn in
    print_s
      [%message
        ""
          ~dw:(tensor dw : Tensor.t)
          ~db:(tensor db : Tensor.t)
          ~dx:(tensor dx : Tensor.t)]
  in
  show (eval ~f:(fun () -> (Fox.grad objective [@fox]) ~weight ~bias features));
  [%expect
    {|
    ((dw (
       (1)
       (-1.25)))
     (db (2.125))
     (dx ((
       (1.25 -1)
       (1.25 -1)))))
    |}];
  show (Fox.jit ~result:`Host (Fox.grad (Fox.remat objective)) ~weight ~bias features);
  [%expect
    {|
    ((dw (
       (1)
       (-1.25)))
     (db (2.125))
     (dx ((
       (1.25 -1)
       (1.25 -1)))))
    |}]
;;

let%expect_test "compressed reverse products reject forward and higher derivatives" =
  let%fox objective (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let x = Value.reshape x ~dims:[: 1; 1 :] in
    Value.sum ((compressed [@fox]) ?bias:None ~weight:x x)
  in
  let x = bf16 ~dims:[::] [ 1.0625 ] in
  require_does_raise (fun () ->
    eval ~f:(fun () -> (Fox.jvp objective [@fox]) x ~tangents:x));
  [%expect
    {|
    (Invalid_argument
     "Fox_nn.fp8_linear: gradient_scale supports only first-order reverse mode. Omit gradient_scale for forward or higher derivatives.")
    |}];
  require_does_raise (fun () -> Fox.jit ~result:`Host (Fox.jvp objective) x ~tangents:x);
  [%expect
    {|
    (Invalid_argument
     "Fox_nn.fp8_linear: gradient_scale supports only first-order reverse mode. Omit gradient_scale for forward or higher derivatives.")
    |}];
  require_does_raise (fun () -> Fox.jit ~result:`Host (Fox.grad (Fox.grad objective)) x);
  [%expect
    {|
    (Invalid_argument
     "Fox_nn.fp8_linear: gradient_scale supports only first-order reverse mode. Omit gradient_scale for forward or higher derivatives.")
    |}]
;;
