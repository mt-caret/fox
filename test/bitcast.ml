open! Core
open! Ox
open! Expect_test_helpers_core
open Stdlib.Bigarray
open Openxla

let%expect_test "a CPU client has no CUDA compute capability" =
  Backend.load "../native/libopenxla.so";
  print_s
    [%sexp (Client.cuda_capability (Client.cpu ()) : Client.Cuda_capability.t option)];
  [%expect {| () |}]
;;

let%expect_test "bitcast keeps both zero signs, infinities and the NaN payload" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let bits = [| 0; 0x8000; 0x3f80; 0x7f80; 0xff80; 0x7fc5 |] in
  let input =
    Buffer.of_bf16_bits
      client
      (genarray_of_array1 (Array1.of_array int16_unsigned c_layout bits))
  in
  let builder = Builder.create "bitcast" in
  let x = Op.parameter builder ~index:0 (Buffer.shape input) in
  let executable = Executable.compile client (Computation.build (Op.bitcast x U16)) in
  let output = (Executable.run_iarray executable [: input :]).(0) in
  let values = array1_of_genarray (Buffer.to_bigarray output ~kind:int16_unsigned) in
  print_s [%sexp (Array.init (Array1.dim values) ~f:(fun i -> values.{i}) : int array)];
  [%expect {| (0 32768 16256 32640 65408 32709) |}];
  let builder = Builder.create "unequal_widths" in
  let x = Op.parameter builder ~index:0 (Buffer.shape input) in
  require_does_raise (fun () -> Op.bitcast x F32);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Bitcast element widths must match\")") |}]
;;
