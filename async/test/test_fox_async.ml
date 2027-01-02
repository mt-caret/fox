open! Core
open! Ox
open! Async
open! Fox_core
module Transfers = Fox_jit.Transfers

let%expect_test "a wait keeps the device value alive without a transfer" =
  let transfers = Transfers.create () in
  let value = Fox_jit.device_put ~transfers (Value.of_float 2.) in
  let ready = Fox_async.ready value in
  Fox_jit.release value;
  let%bind result = ready in
  print_s [%message (result : unit Or_error.t) (transfers : Transfers.t)];
  [%expect
    {|
    ((result (Ok ()))
     (transfers
      ((uploads 1) (downloads 0) (uploaded_elements 1) (downloaded_elements 0)
       (donations 0))))
    |}];
  let%bind read = Fox_async.to_tensor value in
  print_s [%sexp (read : Tensor.t Or_error.t)];
  [%expect {| (Error (Invalid_argument "Fox: device value has been released")) |}];
  let%map wait = Fox_async.ready value in
  print_s [%sexp (wait : unit Or_error.t)];
  [%expect {| (Error (Invalid_argument "Fox: device value has been released")) |}]
;;

let%expect_test "donation preserves the result of a previously queued read" =
  let%fox increment (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.add x (Value.of_float 1.)
  in
  let transfers = Transfers.create () in
  let step = Fox.jit ~dispatch:`Async ~transfers ~donate:List.return increment in
  let first = step (Fox_jit.device_put ~transfers (Value.of_float 0.)) in
  let before = Fox_async.to_tensor_exn first in
  let second = step first in
  let after = Fox_async.to_tensor_exn second in
  Fox_jit.release second;
  let%bind read = Fox_async.to_tensor first in
  print_s [%sexp (read : Tensor.t Or_error.t)];
  [%expect {| (Error (Invalid_argument "Fox: device value has been donated")) |}];
  let%bind before in
  let%map after in
  print_s [%message (before : Tensor.t) (after : Tensor.t) (transfers : Transfers.t)];
  [%expect
    {|
    ((before 1) (after 2)
     (transfers
      ((uploads 1) (downloads 2) (uploaded_elements 1) (downloaded_elements 2)
       (donations 1))))
    |}]
;;

let%expect_test "copy each representation after releasing the caller's handles" =
  let transfers = Transfers.create () in
  let values =
    [ Value.of_float 3.5
    ; Value.of_float ~type_:Float32 1.25
    ; Value.of_float ~type_:Bfloat16 0.5
    ; Value.indices [: 2; 3; 5 :]
    ; Value.of_tensor (Tensor.of_list Bool [ true; false ])
    ]
  in
  let pending =
    List.map values ~f:(fun host ->
      let value = Fox_jit.device_put ~transfers host in
      let read = Fox_async.to_tensor_exn value in
      Fox_jit.release value;
      read)
  in
  let%bind tensors = Deferred.all pending in
  print_s [%message (tensors : Tensor.t list) (transfers : Transfers.t)];
  [%expect
    {|
    ((tensors (3.5 1.25 0.5 (2 3 5) (true false)))
     (transfers
      ((uploads 5) (downloads 5) (uploaded_elements 8) (downloaded_elements 8)
       (donations 0))))
    |}];
  let source = Tensor.Typed.of_list Float [ 4.; 5. ] in
  let host = Value.of_typed_tensor source in
  let%bind () = Fox_async.ready_exn host in
  let%map original = Fox_async.to_tensor_exn host in
  Tensor.Typed.set source [: 0 :] 10.;
  print_s [%sexp (original : Tensor.t)];
  [%expect {| (10 5) |}]
;;
