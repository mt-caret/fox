open! Core
open! Expect_test_helpers_core
open! Fox_core

let foo x = Value.O.(x * (x + Value.of_float 3.))

let%expect_test "eval_expr" =
  eval ~f:(fun () ->
    let expr = build_expr' ~f:foo ~in_dims:[::] in
    eval_expr' expr (Value.of_float 2.))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect {| (Tensor 10 Float) |}]
;;

let%expect_test "jvp and eval_expr" =
  eval ~f:(fun () ->
    jvp'
      ~f:(fun x ->
        let expr = build_expr' ~f:foo ~in_dims:[::] in
        eval_expr' expr x)
      ~primal:(Value.of_float 2.)
      ~tangent:(Value.of_float 1.))
  |> (fun (~value, ~tangent) -> [%sexp (value : Value.t), (tangent : Value.t)])
  |> print_s;
  [%expect {|
    ((Tensor 10 Float)
     (Tensor 7  Float))
    |}]
;;

let%expect_test "linearize" =
  let y, f_lin =
    eval ~f:(fun () -> linearize' ~f:Value.sin ~primals:(Value.of_float 3.))
  in
  print_s [%message "" (y : Value.t) (Float.sin 3. : float)];
  [%expect
    {| ((y (Tensor 0.14112000805986721 Float)) ("Float.sin 3." 0.14112000805986721)) |}];
  let y' = eval ~f:(fun () -> f_lin (Value.of_float 1.)) in
  print_s [%message "" (y' : Value.t) (Float.cos 3. : float)];
  [%expect
    {|
    ((y' (Tensor -0.98999249660044542 Float))
     ("Float.cos 3." -0.98999249660044542))
    |}];
  let y, f_lin =
    eval ~f:(fun () ->
      linearize'
        ~f:(fun x ->
          let y = Value.O.(Value.sin x * Value.of_float 2.) in
          Value.O.(-y + x))
        ~primals:(Value.of_float 3.))
  in
  let y' = eval ~f:(fun () -> f_lin (Value.of_float 1.)) in
  print_s [%message "" (y : Value.t) (y' : Value.t)];
  [%expect
    {|
    ((y  (Tensor 2.7177599838802657 Float))
     (y' (Tensor 2.9799849932008908 Float)))
    |}];
  let f a =
    let b = Value.sin a in
    let c = Value.neg b in
    c
  in
  let expr = build_expr' ~f ~in_dims:[::] in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    v_1[]: float = sin v_0;
    v_2[]: float = neg v_1;
    ( v_2 )
    |}];
  let expr =
    build_expr
      (module Value.Tuple2)
      (module Value.With_tangent)
      ~f:(fun (a, b) -> jvp' ~f ~primal:a ~tangent:b)
      ~in_tree_def:(Value.Tuple2.tree_def ~dims1:[::] ~dims2:[::])
  in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float v_1[]: float ->
    v_2[]: float = sin v_0;
    v_3[]: float = cos v_0;
    v_4[]: float = mul v_3 v_1;
    v_5[]: float = neg v_2;
    v_6[]: float = neg v_4;
    ( v_5, v_6 )
    |}];
  let expr =
    build_expr'
      ~f:(fun x ->
        let y, _f_lin = linearize' ~f ~primals:x in
        y)
      ~in_dims:[::]
  in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    v_1[]: float = sin v_0;
    v_2[]: float = cos v_0;
    v_3[]: float = neg v_1;
    ( v_3 )
    |}];
  let _y, f_lin = eval ~f:(fun () -> linearize' ~f ~primals:(Value.of_float 0.)) in
  let expr = build_expr' ~f:f_lin ~in_dims:[::] in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 1 Float)
    v_1[]: float = mul c_0 v_0;
    v_2[]: float = neg v_1;
    ( v_2 )
    |}]
;;

let%expect_test "grad" =
  let y, f_vjp = eval ~f:(fun () -> vjp' ~f:Value.sin ~primal:(Value.of_float 3.)) in
  let y' = eval ~f:(fun () -> f_vjp (Value.of_float 1.)) in
  print_s [%message "" (y : Value.t) (y' : Value.t)];
  [%expect
    {|
    ((y  (Tensor 0.14112000805986721  Float))
     (y' (Tensor -0.98999249660044542 Float)))
    |}];
  eval ~f:(fun () -> grad' ~f:(fun x -> Value.O.(x * x)) ~x:(Value.of_float 3.))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect {| (Tensor 6 Float) |}];
  eval ~f:(fun () ->
    grad'
      ~f:(fun x ->
        let y = Value.O.(Value.sin x * Value.of_float 2.) in
        Value.O.(-y + x))
      ~x:(Value.of_float 3.))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect {| (Tensor 2.9799849932008908 Float) |}];
  eval ~f:(fun () ->
    grad'
      ~f:(Value.sum ~keep_dims:false)
      ~x:(Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ])))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    (Tensor
      ((1 1)
       (1 1))
      (dims (2 2))
      (type_ Float))
    |}];
  eval ~f:(fun () ->
    grad'
      ~f:(fun x ->
        Value.broadcast x ~dims:[: 3; 4 :] |> Value.sum ~dims:(`Just [ 1 ]) |> Value.mean)
      ~x:(Value.of_typed_tensor (Tensor.Typed.arange 4)))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect {| (Tensor (1 1 1 1) (dims (4)) (type_ Float)) |}]
;;

let%expect_test "gather and scatter transpose with repeated, non-vector indices" =
  let vec values = Value.of_tensor (Tensor.of_list Float values) in
  let row values = Value.of_tensor (Tensor.of_list2_exn Float [ values ]) in
  let x = vec [ 1.; -2.; 3. ] in
  let dx = vec [ 4.; 5.; 6. ] in
  let dy = row [ 7.; 8.; 9. ] in
  eval ~f:(fun () ->
    (* Comparisons determine the indices, but only the gathered values have tangents. *)
    let indices x =
      Value.select
        ~mask:(Value.gt x (Value.neg x))
        ~on_true:(Value.indices [: 2; 1; 2 :])
        ~on_false:(Value.indices [: 0; 0; 1 :])
      |> Value.reshape ~dims:[: 1; 3 :]
    in
    let gather x = Value.gather x ~dim:(-1) ~indices:(indices x) in
    let ~value:y, ~tangent = jvp' ~f:gather ~primal:x ~tangent:dx in
    let _, pullback = vjp' ~f:gather ~primal:x in
    let scatter_add y = Value.scatter_add y ~dim:(-1) ~indices:(indices x) ~size:3 in
    let scattered, transpose = vjp' ~f:scatter_add ~primal:dy in
    List.iter
      [ y; tangent; pullback dy; scattered; transpose dx ]
      ~f:(fun v -> print_s [%sexp (Value.to_tensor_exn v : Tensor.t)]));
  [%expect {|
    ((3 1 3))
    ((6 4 6))
    (8 0 16)
    (8 0 16)
    ((6 4 6))
    |}]
;;

let%expect_test "non-floating inputs and outputs have no tangents" =
  let x = Value.of_tensor (Tensor.of_list Float [ 1. ]) in
  let _, pullback = eval ~f:(fun () -> vjp' ~f:Fn.id ~primal:x) in
  List.iter
    [ Value.indices [: 0 :]; Value.of_tensor (Tensor.of_list Bool [ true ]) ]
    ~f:(fun discrete ->
      require_does_raise (fun () ->
        eval ~f:(fun () -> jvp' ~f:Fn.id ~primal:discrete ~tangent:discrete));
      [%expect {| (Invalid_argument "Fox.jvp: only float inputs have tangents") |}];
      require_does_raise (fun () -> eval ~f:(fun () -> pullback discrete));
      [%expect
        {|
        (Invalid_argument
         "Fox.vjp: cotangents must match the output shapes and types")
        |}];
      require_does_raise (fun () ->
        eval ~f:(fun () -> vjp' ~f:(fun _ -> discrete) ~primal:x));
      [%expect {| (Invalid_argument "Fox.jvp: only float outputs have tangents") |}])
;;

let%expect_test "a constant output does not hide an input type mismatch" =
  let expr =
    build_expr
      (module Value)
      (module Value)
      ~in_tree_def:(Value_tree.Def.leaf_of_shape { dims = [: 1 :]; type_ = T Int64 })
      ~f:(fun _ -> Value.of_float 1.)
  in
  require_does_raise (fun () ->
    eval_expr' expr (Value.of_tensor (Tensor.of_list Float [ 0. ])));
  [%expect {| (Invalid_argument "Fox.eval_expr: input shape or type mismatch for v_0") |}]
;;
