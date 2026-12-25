open! Core
open! Fox_core
open For_testing

let%expect_test "partially_apply_expr_flat" =
  let known_outputs, expr =
    eval ~f:(fun () ->
      partially_apply_expr_flat
        [ Known (Value.of_float 2.)
        ; Unknown { name = "x"; shape = { dims = [::]; type_ = T Float } }
        ]
        ~f:(function
          | [ x; y ] ->
            let x2 = Value.O.(x * x) in
            (* As a traced output, [x2] (which doesn't depend on the unknown [y]) is
               returned as a constant. *)
            ( [ x2; x ]
            , [ Value.O.((x2 * y) + Value.of_float 3.); x2; Value.O.((y * y) + x2) ]
            , Value.tree_def ~dims:[::] )
          | _ -> assert false))
  in
  print_s ([%sexp_of: Value.t list] known_outputs);
  [%expect {| ((Tensor 4 Float) (Tensor 2 Float)) |}];
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    x[]: float ->
    p_0[]: float = mul x x;
    p_1[]: float = add p_0 (Tensor 4 Float);
    p_2[]: float = mul (Tensor 4 Float) x;
    p_3[]: float = add p_2 (Tensor 3 Float);
    ( p_3, (Tensor 4 Float), p_1 )
    |}]
;;

let%expect_test "partial evaluation uses runtime indices when only the table is known" =
  let table = Value.of_tensor (Tensor.of_list Float [ 2.; 3.; 5. ]) in
  let ids = Value.indices [: 2; 0 :] in
  let known, expr =
    eval ~f:(fun () ->
      partially_apply_expr_flat
        [ Known table; Known ids; Unknown { name = "ids"; shape = Value.shape ids } ]
        ~f:(function
          | [ table; known; runtime ] ->
            let gather indices = Value.gather table ~dim:0 ~indices in
            [ gather known ], [ gather runtime ], Value.tree_def ~dims:[: 2 :]
          | _ -> assert false))
  in
  let replay ids = eval ~f:(fun () -> eval_expr' expr ids) in
  List.iter
    (known @ [ replay ids; replay (Value.indices [: 1; 1 :]) ])
    ~f:(fun value -> print_s [%sexp (Value.to_tensor_exn value : Tensor.t)]);
  [%expect {|
    (5 2)
    (5 2)
    (3 3)
    |}]
;;
