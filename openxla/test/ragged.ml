open! Core
open! Ox
open! Expect_test_helpers_core
open Openxla
module R = Op.Ragged_dot

let%expect_test "grouped rows have distinct projection and weight gradient shapes" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let builder = Builder.create "ragged" in
  let parameter index typ dims =
    Op.parameter builder ~index (Shape.create_iarray typ dims)
  in
  let ids = parameter 0 S64 [: 127 :] in
  let x = parameter 1 BF16 [: 127; 32 :] in
  let w = parameter 2 BF16 [: 4; 32; 16 :] in
  let dy = parameter 3 BF16 [: 127; 16 :] in
  let groups = R.of_ids builder ~groups:4 ids in
  let result =
    [: R.matmul groups ~lhs:x ~rhs:w
     ; R.matmul_transposed groups ~lhs:dy ~rhs:w
     ; R.outer_sum groups ~lhs:x ~rhs:dy
    :]
  in
  Iarray.iter result ~f:(fun op -> Op.shape op |> Shape.to_string |> print_endline);
  [%expect {|
    bf16[127,16]
    bf16[127,32]
    bf16[4,32,16]
    |}];
  let computation = Computation.tuple_iarray result in
  require_does_raise (fun () -> Executable.compile client computation);
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: Ragged dot requires CUDA\")") |}]
;;

let%expect_test "matrix rows and group count must agree with the partition" =
  Backend.load "../native/libopenxla.so";
  let builder = Builder.create "inconsistent" in
  let groups =
    Op.parameter builder ~index:0 (Shape.create_iarray S64 [: 5 :])
    |> R.of_ids builder ~groups:2
  in
  let lhs = Op.parameter builder ~index:1 (Shape.create_iarray F32 [: 4; 3 :]) in
  let rhs = Op.parameter builder ~index:2 (Shape.create_iarray F32 [: 2; 3; 4 :]) in
  require_does_raise (fun () -> R.matmul groups ~lhs ~rhs);
  [%expect
    {|
    (Invalid_argument
     "Openxla.Op.Ragged_dot: incompatible matrix or group dimensions")
    |}];
  require_does_raise (fun () -> R.of_ids builder ~groups:2 lhs);
  [%expect
    {| (Invalid_argument "Openxla.Op.Ragged_dot: expected a nonempty S64 vector") |}]
;;
