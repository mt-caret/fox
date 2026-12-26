open! Core
open! Fox_core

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
