open! Core
open! Ox
open! Fox_core

let%expect_test "RMSNorm divides by the root mean square without centering" =
  let%fox loss
    ~(weight : (Value.t[@shape [ width ]]))
    (x : (Value.t[@shape [ rows; width ]]))
    : (Value.t[@shape []])
    =
    (Fox_nn.rms_norm ~eps:3.5 () [@fox]) ~weight x |> Value.sum
  in
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ [ 3.; 4. ] ]) in
  let weight = Value.of_tensor (Tensor.of_list Float [ 2.; 1. ]) in
  let y = eval ~f:(fun () -> (Fox_nn.rms_norm ~eps:3.5 () [@fox]) ~weight x) in
  print_s [%sexp (y : Value.t)];
  [%expect {| (Tensor ((1.5 1)) (dims (1 2)) (type_ Float)) |}];
  let ~weight, dx = Fox.jit ~result:`Host (Fox.grad loss) ~weight x in
  print_s [%message (weight : Value.t) (dx : Value.t)];
  [%expect
    {|
    ((weight (Tensor (0.75 1) (dims (2)) (type_ Float)))
     (dx (Tensor ((0.265625 -0.0625)) (dims (1 2)) (type_ Float))))
    |}]
;;

let%expect_test "split and interleaved rotary embeddings group different pairs" =
  let table = Fox_nn.Rotary.create ~time:2 ~depth:4 ~theta:100. () in
  let x =
    Tensor.of_list2_exn Float32 (List.init 2 ~f:(fun _ -> [ 1.s; 2.s; 3.s; 4.s ]))
    |> Value.of_tensor
  in
  let show layout =
    let apply = Fox_nn.Rotary.apply ~layout in
    let eager = eval ~f:(fun () -> (apply [@fox]) table x) |> Value.to_tensor_exn in
    let result = Fox.jit ~result:`Host apply table x in
    let jit = Value.to_tensor_exn result in
    if not (Tensor.allclose eager jit)
    then raise_s [%message (eager : Tensor.t) (jit : Tensor.t)];
    let rounded =
      Value.to_typed_tensor_exn Float32 result
      |> Tensor.Typed.map Float ~f:(fun x ->
        Float.round_decimal ~decimal_digits:5 (Float32.to_float x))
      |> Tensor.of_typed
    in
    print_s [%sexp (rounded : Tensor.t)]
  in
  show `Split_half;
  [%expect {| ((1 2 3 4) (-1.98411 1.59067 2.46238 4.17968)) |}];
  show `Interleaved;
  [%expect {| ((1 2 3 4) (-1.14264 1.92208 2.58568 4.27952)) |}]
;;

let%expect_test "rotate the first pair clockwise and leave the second pair alone" =
  let x = Tensor.of_list2_exn Float32 [ [ 1.s; 2.s; 3.s; 4.s ] ] |> Value.of_tensor in
  let rotate = Fox.jit ~result:`Host (Fox_nn.Rotary.apply ~layout:`Split_half) in
  let show offset =
    let table = Fox_nn.Rotary.of_frequencies ~time:1 ~offset [: -1.s; 0.s :] in
    let y = rotate table x |> Value.to_typed_tensor_exn Float32 in
    let rounded =
      Tensor.Typed.map Float y ~f:(fun x ->
        Float.round_decimal ~decimal_digits:5 (Float32.to_float x))
      |> Tensor.of_typed
    in
    print_s [%sexp (rounded : Tensor.t)]
  in
  show 0;
  [%expect {| ((1 2 3 4)) |}];
  show 1;
  [%expect {| ((3.06472 2 0.77944 4)) |}]
;;

let%test_unit "rotary offsets match a full table and preserve the squared norm gradient" =
  let table = Fox_nn.Rotary.create ~offset:37 ~time:3 ~depth:16 () in
  let full = Fox_nn.Rotary.create ~time:40 ~depth:16 () in
  let x =
    Tensor.Typed.F32.init_flat ~dims:[: 2; 4; 3; 16 :] ~f:(fun i ->
      F32.mul #0.001s (F32.of_int i))
    |> Value.of_typed_tensor
  in
  List.iter [ `Interleaved; `Split_half ] ~f:(fun layout ->
    let rotate = Fox_nn.Rotary.apply ~layout [@fox] in
    let check ~expected ~actual =
      let expected = Value.to_tensor_exn expected in
      let actual = Value.to_tensor_exn actual in
      if not (Tensor.allclose actual expected)
      then raise_s [%message (actual : Tensor.t) (expected : Tensor.t)]
    in
    eval ~f:(fun () ->
      let padded =
        let none = ~before:0, ~after:0 in
        Value.pad x ~padding:[: none; none; ~before:37, ~after:0; none :]
      in
      let expected = Value.slice (rotate full padded) ~dim:2 ~start:37 ~stop:40 in
      check ~expected ~actual:(rotate table x));
    let%fox loss (x : (Value.t[@shape dims])) : (Value.t[@shape []]) =
      let y = rotate table x in
      Value.sum (Value.mul y y)
    in
    let expected = eval ~f:(fun () -> Value.scale x 2.) in
    check ~expected ~actual:(Fox.jit ~result:`Host (Fox.grad loss) x))
;;

let%expect_test "runtime rotary positions include the offset and share a compilation" =
  let open Expect_test_helpers_core in
  let table = Fox_nn.Rotary.create ~time:3 ~depth:2 ~offset:7 () in
  let x = Value.of_tensor (Tensor.of_list2_exn Float32 [ [ 1.s; 0.s ] ]) in
  let apply = Fox_nn.Rotary.apply_at ~layout:`Split_half in
  let run = Fox.jit ~print_hlo:true ~result:`Host apply in
  let show position =
    let positions = Value.indices [: position :] in
    let output = run table ~positions x |> Value.to_tensor_exn in
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    let expected =
      let single = Fox_nn.Rotary.create ~time:1 ~depth:2 ~offset:(7 + position) () in
      eval ~f:(fun () -> (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) single x)
      |> Value.to_tensor_exn
    in
    require (Tensor.allclose expected output);
    let rounded =
      Tensor.to_typed_exn Float32 output
      |> Tensor.Typed.map Float ~f:(fun x ->
        Float.round_decimal ~decimal_digits:5 (Float32.to_float x))
      |> Tensor.of_typed
    in
    print_s [%message (position : int) (compilations : int) (rounded : Tensor.t)]
  in
  show 0;
  [%expect
    {|
    ((position     0)
     (compilations 1)
     (rounded ((0.7539 0.65699))))
    |}];
  show 2;
  [%expect
    {|
    ((position     2)
     (compilations 0)
     (rounded ((-0.91113 0.41212))))
    |}];
  show 1;
  [%expect
    {|
    ((position     1)
     (compilations 0)
     (rounded ((-0.1455 0.98936))))
    |}];
  require_does_raise (fun () -> run table ~positions:(Value.indices [: 3 :]) x);
  [%expect {| (Invalid_argument "index 3 out of bounds for size 3") |}]
;;

let%expect_test "positions and gradients use the step axis for every head" =
  let table = Fox_nn.Rotary.create ~time:2 ~depth:4 ~theta:100. () in
  let positions = Value.indices [: 1; 0 :] in
  let rotate = Fox_nn.Rotary.apply_at ~layout:`Interleaved in
  let x =
    Tensor.Typed.F32.init_flat ~dims:[: 1; 2; 2; 4 :] ~f:(fun i ->
      if i % 2 = i / 8 then #1.s else #0.s)
    |> Value.of_typed_tensor
  in
  let show x =
    Value.to_typed_tensor_exn Float32 x
    |> Tensor.Typed.map Float ~f:(fun x ->
      Float.round_decimal ~decimal_digits:4 (Float32.to_float x))
    |> Tensor.of_typed
    |> [%sexp_of: Tensor.t]
    |> print_s
  in
  let apply = Fox.jit ~result:`Host rotate in
  show (apply table ~positions x);
  [%expect
    {|
    ((((0.5403 0.8415 0.995 0.0998) (1 0 1 0))
      ((-0.8415 0.5403 -0.0998 0.995) (0 1 0 1))))
    |}];
  let%fox loss (x : (Value.t[@shape [ batch; heads; 2; 4 ]])) : (Value.t[@shape []]) =
    Value.sum ((rotate [@fox]) table ~positions x)
  in
  show (Fox.jit ~result:`Host (Fox.grad loss) x);
  [%expect
    {|
    ((((1.3818 -0.3012 1.0948 0.8952) (1 1 1 1))
      ((1.3818 -0.3012 1.0948 0.8952) (1 1 1 1))))
    |}];
  Expect_test_helpers_core.require_does_raise (fun () ->
    apply table ~positions:(Value.indices [: 0; -1 :]) x);
  [%expect {| (Invalid_argument "index -1 out of bounds for size 2") |}]
;;
