open! Core
open! Ox
open! Expect_test_helpers_core
open Stdlib.Bigarray
open Openxla

let%expect_test "async downloads preserve row order, raw bits and independent storage" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let input =
    Array2.init int16_unsigned c_layout 3 5 (fun i j ->
      let n = (i * 5) + j in
      0x3f80 + n + if n % 3 = 0 then 0x8000 else 0)
    |> genarray_of_array2
    |> Buffer.of_bf16_bits client
  in
  let builder = Builder.create "download" in
  let x = Op.parameter builder ~index:0 (Buffer.shape input) in
  let y = Op.transpose_iarray x [: 1; 0 :] in
  let empty = Op.slice_iarray y ~starts:[: 0; 0 :] ~limits:[: 5; 0 :] in
  let mask = Op.lt y (Op.zeros_like y) in
  let scalar = Op.scalar_s64 builder #9007199254740993L in
  let executable =
    Computation.tuple_iarray [: empty; mask; scalar; y :] |> Executable.compile client
  in
  match Executable.run_donating_async executable [ Borrow input ] with
  | [ empty; mask; scalar; data ] ->
    let dims = Genarray.dims (Buffer.to_bf16_bits empty) in
    print_s [%sexp (dims : int array)];
    [%expect {| (5 0) |}];
    let mask = reshape_1 (Buffer.to_bigarray mask ~kind:char) 15 in
    print_s [%sexp (Array.init 15 ~f:(fun i -> Char.to_int mask.{i}) : int array)];
    [%expect {| (1 0 0 0 1 0 0 0 1 1 0 0 0 1 0) |}];
    let value = Genarray.get (Buffer.to_bigarray scalar ~kind:int64) [||] in
    print_s [%sexp (value : int64)];
    [%expect {| 9007199254740993 |}];
    require_does_raise (fun () -> Buffer.to_bigarray data ~kind:int16_unsigned);
    [%expect
      {|
      (Invalid_argument
       "Openxla.Buffer.to_bigarray: kind does not match buffer element type")
      |}];
    Genarray.fill (Buffer.to_bf16_bits data) 0;
    let bits = array2_of_genarray (Buffer.to_bf16_bits data) in
    print_s
      [%sexp
        (Array.init (Array2.dim1 bits) ~f:(fun i ->
           Array.init (Array2.dim2 bits) ~f:(fun j -> bits.{i, j}))
         : int array array)];
    [%expect
      {|
      ((49024 16261 16266)
       (16257 49030 16267)
       (16258 16263 49036)
       (49027 16264 16269)
       (16260 49033 16270))
      |}]
  | _ -> failwith "Expected four outputs"
;;
