open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

(* Tensor.allclose accepts matching infinities and uses a relative tolerance for Float32.
   These smoke tests require finite values within an absolute tolerance. *)
let float32 ~label ~atol ~expected ~actual =
  let expected = Value.to_typed_tensor_exn Float32 expected in
  let actual = Value.to_typed_tensor_exn Float32 actual in
  let expected_shape = Tensor.Typed.shape expected in
  let actual_shape = Tensor.Typed.shape actual in
  if not (Shape.equal expected_shape actual_shape)
  then raise_s [%message label (expected_shape : Shape.t) (actual_shape : Shape.t)];
  Tensor.Typed.iteri expected ~f:(fun index expected ->
    let expected = Float32.to_float expected in
    let actual = Float32.to_float (Tensor.Typed.get actual index) in
    let diff = Float.abs (actual -. expected) in
    if not (Float.is_finite diff && Float.(diff <= atol))
    then
      raise_s
        [%message
          label (index : int iarray) (expected : float) (actual : float) (atol : float)])
;;

(* Tensor.allclose compares Bool and Int64 exactly. *)
let exact ~label ~expected ~actual =
  let expected = Value.to_tensor_exn expected in
  let actual = Value.to_tensor_exn actual in
  if not (Tensor.allclose expected actual)
  then raise_s [%message label (expected : Tensor.t) (actual : Tensor.t)]
;;

let%expect_test "check every element, including nonfinite values" =
  let vector x = Tensor.of_list Float32 [ 1.s; x ] |> Value.of_tensor in
  let check ~expected ~actual =
    float32 ~label:"grad" ~atol:0.25 ~expected:(vector expected) ~actual:(vector actual)
  in
  let mismatch ~expected ~actual =
    require_does_raise ~sexp_style:To_string_hum (fun () -> check ~expected ~actual)
  in
  check ~expected:1.s ~actual:1.25s;
  [%expect {||}];
  mismatch ~expected:1.s ~actual:1.5s;
  [%expect {| (grad (index (1)) (expected 1) (actual 1.5) (atol 0.25)) |}];
  mismatch ~expected:1.s ~actual:Float32.nan;
  [%expect {| (grad (index (1)) (expected 1) (actual NAN) (atol 0.25)) |}];
  mismatch ~expected:Float32.nan ~actual:1.s;
  [%expect {| (grad (index (1)) (expected NAN) (actual 1) (atol 0.25)) |}];
  mismatch ~expected:1.s ~actual:Float32.neg_infinity;
  [%expect {| (grad (index (1)) (expected 1) (actual -INF) (atol 0.25)) |}];
  mismatch ~expected:Float32.infinity ~actual:Float32.infinity;
  [%expect {| (grad (index (1)) (expected INF) (actual INF) (atol 0.25)) |}];
  require_does_raise (fun () ->
    float32
      ~label:"grad"
      ~atol:0.25
      ~expected:(vector 1.s)
      ~actual:(Tensor.of_list Float32 [ 1.s; 1.s; 1.s ] |> Value.of_tensor));
  [%expect
    {|
    (grad
      (expected_shape ((dims (2)) (type_ Float32)))
      (actual_shape ((dims (3)) (type_ Float32))))
    |}]
;;
