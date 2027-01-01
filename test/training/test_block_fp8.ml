open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core
module B = Fox_nn.Block_fp8

let matrix ~rows ~columns f =
  Tensor.init Float32 ~dims:[: rows; columns :] ~f:(fun i ->
    Float32.of_float (f ~row:i.:(0) ~column:i.:(1)))
  |> Value.of_tensor
;;

let at x ~row ~column =
  Tensor.get_exn Float32 (Value.to_tensor_exn x) [: row; column :] |> Float32.to_float
;;

let%expect_test "a weight outlier changes its whole tile, an activation only its row" =
  let x =
    matrix ~rows:129 ~columns:129 (fun ~row ~column ->
      match row, column with
      | 0, 0 -> 448. *. 1024.
      | 1, 1 -> 1.
      | 0, 128 -> -3.5
      | 128, 0 -> 7.
      | _ -> 0.)
  in
  let run operand =
    let format = B.Blockwise in
    let ~values, ~scales = Fox.jit ~result:`Host (B.quantize ~format ~operand) x in
    let y = Fox.jit ~result:`Host (B.dequantize ~format ~operand) ~values ~scales in
    let small = at y ~row:1 ~column:1 in
    let outlier = at y ~row:0 ~column:0 in
    print_s [%message (small : float) (outlier : float)];
    scales
  in
  let weights = run Weight in
  print_s [%sexp (weights : Value.t)];
  [%expect
    {|
    ((small   0)
     (outlier 458752))
    (Tensor
      ((1024     0.0078125)
       (0.015625 1))
      (dims (2 2))
      (type_ Float32))
    |}];
  let activations = run Activation in
  print_s [%sexp (Value.dims activations : int iarray)];
  [%expect {|
    ((small   1)
     (outlier 458752))
    (129 2)
    |}]
;;

let%expect_test "MX scales straddle exact E4M3 thresholds and round half to even" =
  let x =
    matrix ~rows:1 ~columns:34 (fun ~row:_ ~column ->
      match column with
      | 0 -> 448.
      | 1 -> 1.0625
      | 2 -> 1.1875
      | 32 -> 448. +. 0x1p-15
      | _ -> 0.)
  in
  let ~values, ~scales =
    Fox.jit ~result:`Host (B.quantize ~format:Mxfp8 ~operand:Activation) x
  in
  let at column = at values ~row:0 ~column in
  let rounded = List.map [ 0; 1; 2; 32 ] ~f:at in
  print_s [%message (scales : Value.t) (rounded : float list)];
  [%expect
    {|
    ((scales (Tensor ((1 2)) (dims (1 2)) (type_ Float32)))
     (rounded (448 1 1.25 224)))
    |}]
;;

let%expect_test "MX scale stays exact at every normal power-of-two transition" =
  let rows = 3 * 246 in
  let x =
    matrix ~rows ~columns:1 (fun ~row ~column:_ ->
      let delta = Float.of_int ((row % 3) - 1) *. 0x1p-15 in
      Float.ldexp (448. +. delta) ((row / 3) - 126))
  in
  let run scales =
    let count =
      List.count (List.init rows ~f:Fn.id) ~f:(fun row ->
        let exponent = (row / 3) - 126 + if row % 3 = 2 then 1 else 0 in
        Float.equal (at scales ~row ~column:0) (Float.ldexp 1. exponent))
    in
    print_s [%message (count : int) (rows : int)]
  in
  let q = B.quantize ~format:Mxfp8 ~operand:Weight in
  let ~values:_, ~scales = eval ~f:(fun () -> (q [@fox]) x) in
  run scales;
  [%expect {|
    ((count 738)
     (rows  738))
    |}];
  let ~values:_, ~scales = Fox.jit ~result:`Host q x in
  run scales;
  [%expect {|
    ((count 738)
     (rows  738))
    |}]
;;

let%expect_test "zero and nonfinite values never make a scale zero, infinite or NaN" =
  let nonfinite = [ Float.infinity; Float.neg_infinity; Float.nan ] in
  let x =
    [ [ 0.; 0.; 0.; 0. ]; nonfinite @ [ 3.5 ]; nonfinite @ [ 0. ] ]
    |> List.map ~f:(List.map ~f:Float32.of_float)
    |> Tensor.of_list2_exn Float32
    |> Value.of_tensor
  in
  let show format =
    let ~values, ~scales =
      Fox.jit ~result:`Host (B.quantize ~format ~operand:Activation) x
    in
    print_s [%message (values : Value.t) (scales : Value.t)]
  in
  show Blockwise;
  [%expect
    {|
    ((values (
       Tensor
       ((0   0    0   0)
        (448 -448 NAN 448)
        (448 -448 NAN 0))
       (dims (3 4))
       (type_ Float32)))
     (scales (
       Tensor
       ((1)
        (0.0078125)
        (1))
       (dims (3 1))
       (type_ Float32))))
    |}];
  show Mxfp8;
  [%expect
    {|
    ((values (
       Tensor
       ((0   0    0   0)
        (448 -448 NAN 448)
        (448 -448 NAN 0))
       (dims (3 4))
       (type_ Float32)))
     (scales (
       Tensor
       ((1)
        (0.0078125)
        (1))
       (dims (3 1))
       (type_ Float32))))
    |}]
;;

let%expect_test "reconstruction validates the whole scale grid" =
  let values = matrix ~rows:2 ~columns:33 (fun ~row:_ ~column:_ -> 1.) in
  let ~values, ~scales =
    eval ~f:(fun () -> (B.quantize ~format:Blockwise ~operand:Weight [@fox]) values)
  in
  require_does_raise (fun () ->
    eval ~f:(fun () ->
      (B.dequantize ~format:Mxfp8 ~operand:Weight [@fox]) ~values ~scales));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function dequantize"
     ("Fox shape mismatch"
       (path scales)
       (axis 0)
       (dim (Var rows))
       (expected 2)
       (actual   1)))
    |}]
;;

let%expect_test "zero-size axes retain their logical extents" =
  let show ~rows ~columns =
    let x = matrix ~rows ~columns (fun ~row:_ ~column:_ -> 0.) in
    let ~values, ~scales =
      Fox.jit ~result:`Host (B.quantize ~format:Blockwise ~operand:Weight) x
    in
    let values = Value.dims values in
    let scales = Value.dims scales in
    print_s [%message (values : int iarray) (scales : int iarray)]
  in
  show ~rows:0 ~columns:129;
  [%expect {|
    ((values (0 129))
     (scales (0 2)))
    |}];
  show ~rows:4 ~columns:0;
  [%expect {|
    ((values (4 0))
     (scales (1 0)))
    |}]
;;
