open! Core
open! Fox_core

(* - foo(x) = x(x + 3) = x^2 + 3x
   - foo'(x) = 2x + 3
   - foo''(x) = 2
   - foo'''(x) = 0
*)
let foo x = Value.O.(x * (x + Value.of_float 3.))

let%expect_test "foo" =
  eval ~f:(fun () -> foo (Value.of_float 2.)) |> [%sexp_of: Value.t] |> print_s;
  [%expect {| (Tensor 10 Float) |}]
;;

let%expect_test "jvp'" =
  eval ~f:(fun () ->
    jvp
      (module Value)
      (module Value)
      ~f:foo
      ~primals:(Value.of_float 2.)
      ~tangents:(Value.of_float 1.))
  |> (fun (~value, ~tangent) -> [%sexp (value : Value.t), (tangent : Value.t)])
  |> print_s;
  [%expect {| ((Tensor 10 Float) (Tensor 7 Float)) |}]
;;

let%expect_test "jvp" =
  eval ~f:(fun () -> jvp' ~f:foo ~primal:(Value.of_float 2.) ~tangent:(Value.of_float 1.))
  |> (fun (~value, ~tangent) -> [%sexp (value : Value.t), (tangent : Value.t)])
  |> print_s;
  [%expect {| ((Tensor 10 Float) (Tensor 7 Float)) |}];
  eval ~f:(fun () ->
    jvp'
      ~f:(fun x ->
        let ~value:_, ~tangent = jvp' ~f:foo ~primal:x ~tangent:(Value.of_float 1.) in
        tangent)
      ~primal:(Value.of_float 2.)
      ~tangent:(Value.of_float 1.))
  |> (fun (~value, ~tangent) -> [%sexp (value : Value.t), (tangent : Value.t)])
  |> print_s;
  [%expect {| ((Tensor 7 Float) (Tensor 2 Float)) |}]
;;

let%expect_test "nth_order_derivative" =
  let print ~n =
    eval ~f:(fun () -> nth_order_derivative ~n ~f:foo ~x:(Value.of_float 2.))
    |> [%sexp_of: Value.t]
    |> print_s
  in
  print ~n:0;
  [%expect {| (Tensor 10 Float) |}];
  print ~n:1;
  [%expect {| (Tensor 7 Float) |}];
  print ~n:2;
  [%expect {| (Tensor 2 Float) |}];
  print ~n:3;
  [%expect {| (Tensor 0 Float) |}];
  print ~n:4;
  [%expect {| (Tensor 0 Float) |}]
;;

let%expect_test "pertubation confusion avoidance" =
  let f x =
    let g (_y : Value.t) = x in
    let should_be_zero = derivative ~f:g ~x:(Value.of_float 0.) in
    Value.O.(x * should_be_zero)
  in
  eval ~f:(fun () -> derivative ~f ~x:(Value.of_float 0.))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect {| (Tensor 0 Float) |}]
;;

let%expect_test "stop_gradient ignores even a nonfinite tangent" =
  let vector xs = Value.of_tensor (Tensor.of_list Float32 xs) in
  let ~value, ~tangent =
    eval ~f:(fun () ->
      jvp'
        ~f:Value.stop_gradient
        ~primal:(vector [ 1.s; 2.s ])
        ~tangent:(vector [ Float32.nan; Float32.infinity ]))
  in
  print_s [%message (value : Value.t) (tangent : Value.t)];
  [%expect
    {|
    ((value (Tensor (1 2) (dims (2)) (type_ Float32)))
     (tangent (Tensor (0 0) (dims (2)) (type_ Float32))))
    |}]
;;

let%expect_test "only the stopped path is constant, even across nested gradients" =
  let f = remat ~f:(fun x -> Value.mul x (Value.stop_gradient x)) in
  let first x = grad' ~f ~x in
  let second x = grad' ~f:first ~x in
  let x = Value.of_float 3. in
  eval ~f:(fun () ->
    print_s [%message (f x : Value.t) (first x : Value.t) (second x : Value.t)]);
  [%expect
    {|
    (("f x" (Tensor 9 Float)) ("first x" (Tensor 3 Float))
     ("second x" (Tensor 0 Float)))
    |}];
  let compiled = Staged.unstage (Fox_jit.jit' ~f:second ()) in
  print_s [%sexp (compiled x |> Value.to_tensor_exn : Tensor.t)];
  [%expect {| 0 |}]
;;
