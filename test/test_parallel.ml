open! Core
open! Expect_test_helpers_core
open! Fox_core

let%expect_test "an unreplicated program has a single replica, numbered zero" =
  let%fox reduce (x : (Value.t[@shape [ n ]]))
    : sum:(Value.t[@shape [ n ]])
      * mean:(Value.t[@shape [ n ]])
      * index:(Value.t[@shape []])
    =
    let open Fox.Parallel in
    ~sum:(psum x), ~mean:(pmean x), ~index:(axis_index ())
  in
  let x = Value.of_tensor (Tensor.of_list Float32 [ -1.5s; 2.25s ]) in
  let show (~sum, ~mean, ~index) =
    print_s [%message (sum : Value.t) (mean : Value.t) (index : Value.t)]
  in
  show (eval ~f:(fun () -> (reduce [@fox]) x));
  [%expect
    {|
    ((sum (Tensor (-1.5 2.25) (dims (2)) (type_ Float32)))
     (mean (Tensor (-1.5 2.25) (dims (2)) (type_ Float32)))
     (index (Tensor 0 Int64)))
    |}];
  show (Fox.jit ~result:`Host reduce x);
  [%expect
    {|
    ((sum (Tensor (-1.5 2.25) (dims (2)) (type_ Float32)))
     (mean (Tensor (-1.5 2.25) (dims (2)) (type_ Float32)))
     (index (Tensor 0 Int64)))
    |}]
;;

let%expect_test "only the sum supports integer tensors" =
  let ids = Value.indices [: 0; -1; 3 :] in
  let sum = eval ~f:(fun () -> Fox.Parallel.psum ids) in
  print_s [%sexp (sum : Value.t)];
  [%expect {| (Tensor (0 -1 3) (dims (3)) (type_ Int64)) |}];
  require_does_raise (fun () -> eval ~f:(fun () -> Fox.Parallel.pmean ids));
  [%expect
    {|
    ("infer_shape: Pmean: Int64 not supported" (
      op (Pmean ((dims (3)) (type_ Int64)))))
    |}];
  let mask = Tensor.of_lit Bool true |> Value.of_tensor in
  require_does_raise (fun () -> eval ~f:(fun () -> Fox.Parallel.psum mask));
  [%expect
    {| ("infer_shape: Psum: Bool not supported" (op (Psum ((dims ()) (type_ Bool))))) |}]
;;

let%fox product (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
  let mean = Fox.Parallel.pmean x in
  let sum = Fox.Parallel.psum x in
  Value.mul sum mean
;;

let%expect_test "the JVP and transpose reduce directions and cotangents" =
  let vector xs = Value.of_tensor (Tensor.of_list Float xs) in
  let x = vector [ 2.; 3. ] in
  let ~value, ~tangent =
    Fox.jit ~result:`Host (Fox.jvp product) x ~tangents:(vector [ 0.5; -2. ])
  in
  print_s [%message (value : Value.t) (tangent : Value.t)];
  [%expect
    {|
    ((value (Tensor (4 9) (dims (2)) (type_ Float)))
     (tangent (Tensor (2 -12) (dims (2)) (type_ Float))))
    |}];
  let ~value, ~cotangent =
    Fox.jit ~result:`Host (Fox.vjp (Fox.remat product)) x ~cotangents:(vector [ 3.; 0. ])
  in
  print_s [%message (value : Value.t) (cotangent : Value.t)];
  [%expect
    {|
    ((value (Tensor (4 9) (dims (2)) (type_ Float)))
     (cotangent (Tensor (12 0) (dims (2)) (type_ Float))))
    |}]
;;

let%expect_test "remat keeps forward reductions and only communicates their adjoints" =
  let%fox loss (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    (Fox.remat product [@fox]) x |> Value.sum
  in
  let expr = Fox.Fn.trace (Fox.grad loss) ~in_tree_def:(Value.tree_def ~dims:[: 2 :]) in
  let reductions =
    List.filter_map expr.equations ~f:(fun { var; op } ->
      match op with
      | Psum _ | Pmean _ ->
        let pass = if Map.mem expr.replay_blocks var then "backward" else "forward" in
        Some (pass, Op.map op ~f:(fun _ -> ()))
      | _ -> None)
  in
  print_s [%sexp (reductions : (string * unit Op.t) list)];
  [%expect
    {|
    ((forward  (Pmean ()))
     (forward  (Psum  ()))
     (backward (Psum  ()))
     (backward (Pmean ())))
    |}]
;;

let%expect_test "outside pmap, gather inserts a singleton axis and scatter removes it" =
  let%fox exchange (x : (Value.t[@shape [ n ]]))
    : rows:(Value.t[@shape [ 1; n ]]) * row:(Value.t[@shape [ n ]])
    =
    let rows = Fox.Parallel.all_gather x in
    ~rows, ~row:(Fox.Parallel.psum_scatter rows)
  in
  let x = Value.indices [: 3; 4 :] in
  let show (~rows, ~row) = print_s [%message (rows : Value.t) (row : Value.t)] in
  show (eval ~f:(fun () -> (exchange [@fox]) x));
  [%expect
    {|
    ((rows (Tensor ((3 4)) (dims (1 2)) (type_ Int64)))
     (row (Tensor (3 4) (dims (2)) (type_ Int64))))
    |}];
  show (Fox.jit ~result:`Host exchange x);
  [%expect
    {|
    ((rows (Tensor ((3 4)) (dims (1 2)) (type_ Int64)))
     (row (Tensor (3 4) (dims (2)) (type_ Int64))))
    |}];
  require_does_raise (fun () ->
    eval ~f:(fun () -> Fox.Parallel.psum_scatter (Value.of_float 1.)));
  [%expect
    {| ("psum_scatter: expected one leading row per replica" (replicas 1) (dims ())) |}]
;;
