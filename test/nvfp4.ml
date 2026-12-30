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
