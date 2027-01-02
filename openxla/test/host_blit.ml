open! Core
open! Ox
open! Expect_test_helpers_core
open Stdlib.Bigarray
open Openxla

let%expect_test "download into a slice and reuse the same destination" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let storage = Array1.of_array int32 c_layout [| -1l; 0l; 0l; -1l |] in
  let dst = genarray_of_array1 (Array1.sub storage 1 2) in
  let print () = print_s [%sexp (Array.init 4 ~f:(fun i -> storage.{i}) : int32 array)] in
  let read values =
    let src = Array1.of_array int32 c_layout values |> genarray_of_array1 in
    Buffer.with_release (Buffer.of_bigarray client src) (fun buffer ->
      Buffer.blit_to_bigarray buffer ~dst);
    print ()
  in
  read [| 7l; 42l |];
  [%expect {| (-1 7 42 -1) |}];
  read [| 19l; 3l |];
  [%expect {| (-1 19 3 -1) |}];
  require_does_raise (fun () -> read [| 55l |]);
  [%expect
    {| (Invalid_argument "Openxla: destination shape or kind does not match buffer") |}];
  print ();
  [%expect {| (-1 19 3 -1) |}]
;;

let%expect_test "BF16 bits are distinct from U16 even though the storage matches" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let src =
    Array1.of_array int16_unsigned c_layout [| 0x8000; 0x7fc3 |] |> genarray_of_array1
  in
  let copy = Array1.create int16_unsigned c_layout 2 in
  let dst = genarray_of_array1 copy in
  let buffer = Buffer.of_bf16_bits client src in
  require_does_raise (fun () -> Buffer.blit_to_bigarray buffer ~dst);
  [%expect
    {| (Invalid_argument "Openxla: destination shape or kind does not match buffer") |}];
  Buffer.blit_to_bf16_bits buffer ~dst;
  printf "%04x %04x\n" copy.{0} copy.{1};
  [%expect {| 8000 7fc3 |}]
;;
