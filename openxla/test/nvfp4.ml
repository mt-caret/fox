open! Core
open! Ox
open! Expect_test_helpers_core
open Stdlib.Bigarray
open Openxla

let%expect_test "narrow finite values saturate and ties round to even" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let input =
    [| -500.; -5.; -2.5; 0.; 0.0009765625; 0.001; 0.25; 0.75; 1.25; 1.75; 3.5; 5.; 500. |]
    |> Array1.of_array float32 c_layout
    |> genarray_of_array1
    |> Buffer.of_bigarray client
  in
  let x = Op.parameter (Builder.create "narrow") ~index:0 (Buffer.shape input) in
  let f = Computation.tuple_iarray [: Op.round_f4e2m1fn x; Op.round_f8e4m3fn x :] in
  let outputs = Executable.run_iarray (Executable.compile client f) [: input :] in
  Array.iter outputs ~f:(fun buffer ->
    let a = array1_of_genarray (Buffer.to_bigarray buffer ~kind:float32) in
    print_s [%sexp (Array.init (Array1.dim a) ~f:(fun i -> a.{i}) : float array)]);
  [%expect
    {|
    (-6 -4 -2 0 0 0 0 1 1 2 4 4 6)
    (-448 -5 -2.5 0 0 0.001953125 0.25 0.75 1.25 1.75 3.5 5 448)
    |}]
;;

let%expect_test "E4M3FN byte patterns include subnormals, signed zeros and NaNs" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let input =
    [| 0; 0x80; 1; 0x81; 0x38; 0xb8; 0x7e; 0xfe; 0x7f; 0xff |]
    |> Array1.of_array int8_unsigned c_layout
    |> genarray_of_array1
    |> Buffer.of_bigarray client
  in
  let x = Op.parameter (Builder.create "decode_e4m3fn") ~index:0 (Buffer.shape input) in
  let f = Computation.build (Op.decode_f8e4m3fn x) in
  let output = (Executable.run_iarray (Executable.compile client f) [: input :]).(0) in
  let values = array1_of_genarray (Buffer.to_bigarray output ~kind:float32) in
  let all = Array.init (Array1.dim values) ~f:(fun i -> values.{i}) in
  print_s [%sexp (Array.sub all ~pos:0 ~len:8 : float array)];
  [%expect {| (0 -0 0.001953125 -0.001953125 1 -1 448 -448) |}];
  let nan_codes = Array.sub all ~pos:8 ~len:2 in
  print_s [%sexp (Array.map nan_codes ~f:Float.is_nan : bool array)];
  [%expect {| (true true) |}];
  let x =
    Op.parameter (Builder.create "wrong_input") ~index:0 (Shape.create_iarray F32 [::])
  in
  require_does_raise (fun () -> Op.decode_f8e4m3fn x);
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: E4M3FN decoding expects U8\")") |}]
;;

let%expect_test "E5M2 has two fraction bits and saturates infinities" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let round xs =
    let input =
      xs
      |> Array1.of_array float32 c_layout
      |> genarray_of_array1
      |> Buffer.of_bigarray client
    in
    let x = Op.parameter (Builder.create "e5m2") ~index:0 (Buffer.shape input) in
    let f = Computation.build (Op.round_f8e5m2 x) in
    let output = (Executable.run_iarray (Executable.compile client f) [: input :]).(0) in
    let a = array1_of_genarray (Buffer.to_bigarray output ~kind:float32) in
    Array.init (Array1.dim a) ~f:(fun i -> a.{i})
  in
  let ties = round [| 1.125; 1.375; 1.625; 1.875; 500. |] in
  print_s [%sexp (ties : float array)];
  [%expect {| (1 1.5 1.5 2 512) |}];
  let subnormals =
    round [| 0x1p-17; 0x1p-16; 0x1.8p-16; 0x1.cp-15 |]
    |> Array.map ~f:(fun x -> x *. 0x1p16)
  in
  print_s [%sexp (subnormals : float array)];
  [%expect {| (0 1 2 4) |}];
  let limits =
    round [| Float.neg_infinity; -60_000.; 57_344.; 60_000.; Float.infinity; Float.nan |]
  in
  print_s [%sexp (limits : float array)];
  [%expect {| (-57344 -57344 57344 57344 57344 NAN) |}]
;;

let%expect_test "each NVFP4 row has one scale per 16 columns" =
  Backend.load "../native/libopenxla.so";
  let b = Builder.create "blocked" in
  let matrix index ~rows ~cols =
    Op.parameter b ~index (Shape.create_iarray F32 [: rows; cols :])
  in
  let lhs = matrix 0 ~rows:128 ~cols:64 in
  let rhs = matrix 1 ~rows:256 ~cols:64 in
  let lhs_scales = matrix 2 ~rows:128 ~cols:4 in
  let rhs_scales = matrix 3 ~rows:256 ~cols:4 in
  let scale = Op.parameter b ~index:4 (Shape.create_iarray F32 [::]) in
  let dot = Op.nvfp4_dot ~lhs ~rhs ~lhs_scales in
  dot ~rhs_scales ~scale |> Op.shape |> Shape.to_string |> print_endline;
  [%expect {| f32[128,256] |}];
  require_does_raise (fun () -> dot ~rhs_scales:lhs_scales ~scale);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: NVFP4 needs one scale per 16 values of each row\")") |}];
  require_does_raise (fun () -> dot ~rhs_scales ~scale:lhs);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: NVFP4 global scale must be an F32 scalar\")") |}]
;;

let%expect_test "a transposed weight still contracts over contiguous blocks" =
  Backend.load "../native/libopenxla.so";
  let b = Builder.create "transposed_weight" in
  let matrix index ~rows ~cols =
    Op.parameter b ~index (Shape.create_iarray F32 [: rows; cols :])
  in
  let transpose x = Op.transpose_iarray x [: 1; 0 :] in
  let dot =
    Op.nvfp4_dot
      ~lhs:(matrix 0 ~rows:128 ~cols:64)
      ~rhs:(transpose (matrix 1 ~rows:64 ~cols:256))
      ~lhs_scales:(matrix 2 ~rows:128 ~cols:4)
      ~rhs_scales:(transpose (matrix 3 ~rows:4 ~cols:256))
      ~scale:(Op.parameter b ~index:4 (Shape.create_iarray F32 [::]))
  in
  let hlo = Computation.build dot |> Computation.to_hlo_text in
  String.split_lines hlo
  |> List.iter ~f:(fun line ->
    let pattern = "operand_layout_constraints=" in
    Option.iter (String.substr_index line ~pattern) ~f:(fun pos ->
      String.drop_prefix line pos
      |> String.substr_replace_all ~pattern:", " ~with_:"\n"
      |> print_endline));
  [%expect
    {|
    operand_layout_constraints={f4e2m1fn[128,64]{1,0}
    f4e2m1fn[256,64]{1,0}
    f8e4m3fn[128,4]{1,0}
    f8e4m3fn[256,4]{1,0}
    f32[]}
    |}]
;;

let%expect_test "packed rows use one scale for eight bytes" =
  Backend.load "../native/libopenxla.so";
  let b = Builder.create "packed" in
  let matrix index kind ~rows ~cols =
    Op.parameter b ~index (Shape.create_iarray kind [: rows; cols :])
  in
  let lhs = matrix 0 U8 ~rows:128 ~cols:64 in
  let rhs = matrix 1 U8 ~rows:256 ~cols:64 in
  let lhs_scales = matrix 2 F32 ~rows:128 ~cols:8 in
  let rhs_scales = matrix 3 F32 ~rows:256 ~cols:8 in
  let scale = Op.parameter b ~index:4 (Shape.create_iarray F32 [::]) in
  let dot = Op.packed_nvfp4_dot ~lhs ~lhs_scales ~scale in
  dot ~rhs ~rhs_scales |> Op.shape |> Shape.to_string |> print_endline;
  [%expect {| f32[128,256] |}];
  require_does_raise (fun () -> dot ~rhs:rhs_scales ~rhs_scales);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Packed NVFP4 inputs must be U8 matrices\")") |}];
  require_does_raise (fun () -> dot ~rhs:(matrix 5 U8 ~rows:256 ~cols:56) ~rhs_scales);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Packed NVFP4 needs equal nonempty row sizes divisible by 16 bytes\")") |}];
  require_does_raise (fun () -> dot ~rhs ~rhs_scales:(matrix 6 F32 ~rows:256 ~cols:4));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: NVFP4 needs one scale per 16 values of each row\")") |}]
;;
