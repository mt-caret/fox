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
  let show value = print_s [%sexp (Value.to_tensor_exn value : Tensor.t)] in
  List.iter known ~f:show;
  [%expect {| (5 2) |}];
  show (replay ids);
  [%expect {| (5 2) |}];
  show (replay (Value.indices [: 1; 1 :]));
  [%expect {| (3 3) |}]
;;

let%expect_test "nested partial evaluations keep their inputs distinct" =
  let trace ~f =
    let shape = { Shape.dims = [::]; type_ = T Float } in
    let _, expr =
      partially_apply_expr_flat
        [ Unknown { name = "a_0"; shape } ]
        ~f:(function
          | [ x ] -> [], [ f x ], Value.tree_def ~dims:[::]
          | _ -> assert false)
    in
    expr
  in
  let show ~f =
    let result = eval ~f:(fun () -> eval_expr' (trace ~f) (Value.of_float 10.)) in
    print_s [%sexp (result : Value.t)]
  in
  (* Each trace has a scalar input called a_0. *)
  show ~f:(fun x ->
    let inner = trace ~f:(fun y -> Value.sub x y) in
    eval_expr' inner (Value.of_float 3.));
  [%expect {| (Tensor 7 Float) |}];
  (* Both negations bind p_0 in their respective traces. *)
  show ~f:(fun x ->
    let neg_x = Value.neg x in
    let inner = trace ~f:(fun y -> Value.sub neg_x (Value.neg y)) in
    eval_expr' inner (Value.of_float 3.));
  [%expect {| (Tensor -7 Float) |}];
  (* The tangent parameter introduced by reverse mode is also called a_0. *)
  show ~f:(fun x -> grad' ~x:(Value.of_float 3.) ~f:(fun y -> Value.mul x y));
  [%expect {| (Tensor 10 Float) |}]
;;
