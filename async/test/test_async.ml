open! Core
open! Ox
open! Async
open Stdlib.Bigarray
open Openxla

let client =
  Backend.load "../../native/libopenxla.so";
  Client.cpu ()
;;

let host () = genarray_of_array1 (Array1.of_array int64 c_layout [| 13L; 21L |])
let values array = Array.init 2 ~f:(fun i -> Genarray.get array [| i |])

let%expect_test "local scopes may end before a fresh download finishes" =
  let ready, first, second =
    Buffer.with_scope (fun scope ->
      let input = Buffer.of_bigarray_in scope client (host ()) in
      let ready = Openxla_async.ready_exn input in
      let first = Openxla_async.to_bigarray_exn input ~kind:int64 in
      let second = Openxla_async.to_bigarray_exn input ~kind:int64 in
      print_s [%sexp (Buffer.reference_count input : int)];
      ready, first, second)
  in
  [%expect {| 4 |}];
  let%bind () = ready in
  let%bind first in
  Genarray.fill first 0L;
  let%bind second in
  print_s [%sexp (values second : int64 array)];
  [%expect {| (13 21) |}];
  return ()
;;

let%expect_test "a failing read releases the temporary owner and leaves the original \
                 usable"
  =
  let input = Buffer.of_bigarray client (host ()) in
  let%bind wrong = Openxla_async.to_bigarray input ~kind:float32 in
  print_s [%sexp (Or_error.map wrong ~f:ignore : unit Or_error.t)];
  [%expect
    {|
    (Error
     (Invalid_argument
      "Openxla.Buffer.to_bigarray: kind does not match buffer element type"))
    |}];
  let%bind again = Openxla_async.ready input in
  print_s [%message (again : unit Or_error.t) (Buffer.reference_count input : int)];
  [%expect {| ((again (Ok ())) ("Buffer.reference_count input" 1)) |}];
  return ()
;;

let%expect_test "a failed compilation leaves the worker available for a new program" =
  let builder = Builder.create "two_replicas" in
  let invalid =
    Op.all_gather (Op.reshape_iarray (Op.replica_id builder) [: 1 :]) ~axis:0 ~replicas:2
  in
  let%bind result = Openxla_async.compile client (Computation.build invalid) in
  print_s [%sexp (Or_error.map result ~f:ignore : unit Or_error.t)];
  [%expect
    {|
    (Error
     ("Openxla.Error(\"INVALID_ARGUMENT: The computation requires a different number of replicas\")"))
    |}];
  let builder = Builder.create "negate" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray S64 [: 2 :]) in
  let%bind exe = Openxla_async.compile_exn client (Computation.build (Op.neg x)) in
  let copied =
    let input = Buffer.of_bigarray client (host ()) in
    match Executable.run_donating_async exe [ Donate input ] with
    | [ output ] ->
      let result = Openxla_async.to_bigarray_exn (borrow_ output) ~kind:int64 in
      Buffer.release output;
      result
    | _ -> failwith "Expected one result"
  in
  let%bind array = copied in
  print_s [%sexp (values array : int64 array)];
  [%expect {| (-13 -21) |}];
  return ()
;;

let%expect_test "a BF16 read preserves the bits and outlives its input" =
  let input =
    Array1.of_array int16_unsigned c_layout [| 0x3f80; 0x8000; 0x7fc1 |]
    |> genarray_of_array1
    |> Buffer.of_bf16_bits client
  in
  let pending = Openxla_async.to_bf16_bits_exn (borrow_ input) in
  Buffer.release input;
  let%bind data = pending in
  print_s [%sexp (Array.init 3 ~f:(fun i -> Genarray.get data [| i |]) : int array)];
  [%expect {| (16256 32768 32705) |}];
  return ()
;;

let%expect_test "normal shutdown drains reads even when the consumer drops the result" =
  let%bind report = Process.run_exn ~prog:"./shutdown.exe" ~args:[] () in
  print_string report;
  [%expect
    {|
    (owners 1)
    (Error "Openxla_async: scheduler is shutting down")
    ((queued 65) (remaining 1))
    |}];
  return ()
;;

let%expect_test "a queued read keeps the pre-donation contents" =
  let builder = Builder.create "donate" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray S64 [: 2 :]) in
  let program = Computation.build ~aliases:[ { parameter = 0; output = 0 } ] (Op.neg x) in
  let%bind exe = Openxla_async.compile_exn client program in
  let before, after =
    let input = Buffer.of_bigarray client (host ()) in
    let before = Openxla_async.to_bigarray_exn (borrow_ input) ~kind:int64 in
    match Executable.run_donating_async exe [ Donate input ] with
    | [ output ] ->
      print_s [%sexp (Buffer.donated_parameter (borrow_ output) : int option)];
      let after = Openxla_async.to_bigarray_exn (borrow_ output) ~kind:int64 in
      Buffer.release output;
      before, after
    | _ -> failwith "Expected one result"
  in
  [%expect {| () |}];
  let%bind before in
  let%bind after in
  print_s [%message (values before : int64 array) (values after : int64 array)];
  [%expect {| (("values before" (13 21)) ("values after" (-13 -21))) |}];
  return ()
;;
