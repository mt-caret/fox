open! Core
open! Ox
open! Fox_core

let%expect_test "a shared operand contracts all batch axes with the rows" =
  let show ~side ~lhs ~rhs =
    let matrix dims = Value_tree.Def.leaf_of_shape { dims; type_ = T Bfloat16 } in
    let in_tree_def = Value_tree.Def.pair (matrix lhs) (matrix rhs) in
    let trace =
      build_expr (module Value.Tuple2) (module Value) ~in_tree_def ~f:(fun (a, b) ->
        let product ~lhs ~rhs = Value.sum (Value.matmul ~precision:`Highest lhs rhs) in
        match side with
        | `Left -> grad' ~x:a ~f:(fun lhs -> product ~lhs ~rhs:b)
        | `Right -> grad' ~x:b ~f:(fun rhs -> product ~lhs:a ~rhs))
    in
    (* The last product is the pullback, before restoring singleton axes or reducing any
       remaining partially broadcast dimensions. *)
    let ~lhs, ~rhs, ~product, ~precision =
      List.filter_map trace.equations ~f:(fun eq ->
        match eq.op with
        | Matmul { lhs; rhs; precision; out_type = _ } ->
          Some
            ( ~lhs:(Expr.Atom.dims lhs)
            , ~rhs:(Expr.Atom.dims rhs)
            , ~product:(Expr.Var.dims eq.var)
            , ~precision )
        | _ -> None)
      |> List.last_exn
    in
    print_s
      [%message
        (lhs : int iarray)
          (rhs : int iarray)
          (product : int iarray)
          (precision : Matmul_precision.t)]
  in
  show ~side:`Right ~lhs:[: 2; 3; 4; 5 :] ~rhs:[: 5; 7 :];
  [%expect {| ((lhs (5 24)) (rhs (24 7)) (product (5 7)) (precision Highest)) |}];
  show ~side:`Left ~lhs:[: 1; 4; 5 :] ~rhs:[: 2; 3; 5; 7 :];
  [%expect {| ((lhs (4 42)) (rhs (42 5)) (product (4 5)) (precision Highest)) |}];
  show ~side:`Right ~lhs:[: 2; 3; 4; 5 :] ~rhs:[: 1; 3; 5; 7 :];
  [%expect
    {| ((lhs (2 3 5 4)) (rhs (2 3 4 7)) (product (2 3 5 7)) (precision Highest)) |}]
;;
