open! Core
open! Ox_kernel
open! Fox_core

let%test_unit "unboxed constants and results retain their precision across jit" =
  let f =
    Fox_jit.stateless (fun (module V) x ->
      match V.type_ x with
      | T Float32 -> V.add x (V.of_f32 #1.25s)
      | T Float -> V.add x (V.of_f64 #1.)
      | T Int64 -> V.of_i64 #9_007_199_254_740_993L
      | T Bool -> x)
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let single = run (Value.of_f32 #2.25s) in
  let double = run (Value.of_f64 #16_777_216.) in
  let integer = run (Value.of_i64 #1L) in
  [%test_eq: Float32.t] (F32.box (Value.to_f32_exn single)) 3.5s;
  [%test_eq: float] (F64.box (Value.to_f64_exn double)) 16_777_217.;
  [%test_eq: int64] (I64.box (Value.to_i64_exn integer)) 9_007_199_254_740_993L;
  assert (Exn.does_raise (fun () -> F64.box (Value.to_f64_exn single)))
;;

let%expect_test "stateless tensor arithmetic with an immutable scalar capture" =
  let shifted_square shift =
    Fox_jit.stateless (fun (module V) x ->
      let bias = V.broadcast (V.of_float shift) ~dims:(V.dims x) in
      V.O.((x * x) + bias))
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f:(shifted_square 2.) ()) in
  let x = Value.of_tensor (Tensor.of_list Float [ 3.; 4. ]) in
  print_s [%sexp (run x : Value.t)];
  [%expect {| (Tensor (11 18) (dims (2)) (type_ Float)) |}]
;;

let%expect_test "the partial application cannot retain a mutable cell across calls" =
  let f =
    Fox_jit.stateless (fun (module V) ->
      let seen = { contents = false } in
      fun x ->
        match seen.contents with
        | true -> x
        | false ->
          seen.contents <- true;
          V.neg x)
  in
  let run () = eval ~f:(fun () -> f (Value.of_float 3.)) |> Value.to_float_exn in
  print_s [%sexp ((run (), run ()) : float * float)];
  [%expect {| (-3 -3) |}]
;;
