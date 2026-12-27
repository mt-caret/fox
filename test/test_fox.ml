open! Core
open! Fox_core

let f x =
  let y = Value.O.(Value.sin x * Value.of_float 2.) in
  let z = Value.O.(-y + x) in
  z
;;

let%expect_test "eval" =
  eval ~f:(fun () -> f (Value.of_float 3.)) |> [%sexp_of: Value.t] |> print_s;
  [%expect {| (Tensor 2.7177599838802657 Float) |}]
;;

let%expect_test "jvp" =
  eval ~f:(fun () ->
    jvp' ~f:Value.sin ~primal:(Value.of_float 3.) ~tangent:(Value.of_float 1.)
    |> (fun (~value:_, ~tangent) -> tangent)
    |> [%sexp_of: Value.t]
    |> print_s;
    Value.cos (Value.of_float 3.) |> [%sexp_of: Value.t] |> print_s);
  [%expect
    {|
    (Tensor -0.98999249660044542 Float)
    (Tensor -0.98999249660044542 Float)
    |}];
  eval ~f:(fun () -> jvp' ~f ~primal:(Value.of_float 3.) ~tangent:(Value.of_float 1.))
  |> (fun (~value, ~tangent) -> [%sexp (value : Value.t), (tangent : Value.t)])
  |> print_s;
  [%expect {| ((Tensor 2.7177599838802657 Float) (Tensor 2.9799849932008908 Float)) |}];
  eval ~f:(fun () ->
    let deriv ~n =
      nth_order_derivative ~n ~f:Value.sin ~x:(Value.of_float 3.)
      |> [%sexp_of: Value.t]
      |> print_s
    in
    deriv ~n:1;
    [%expect {| (Tensor -0.98999249660044542 Float) |}];
    deriv ~n:2;
    [%expect {| (Tensor -0.14112000805986721 Float) |}];
    deriv ~n:3;
    [%expect {| (Tensor 0.98999249660044542 Float) |}];
    deriv ~n:4;
    [%expect {| (Tensor 0.14112000805986721 Float) |}])
;;
