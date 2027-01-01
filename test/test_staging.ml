open! Core
open! Expect_test_helpers_core
open! Fox_core

let foo x = Value.O.(x * (x + Value.of_float 3.))

let%expect_test "build_expr" =
  let expr = build_expr' ~f:foo ~in_dims:[::] in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 3 Float)
    v_1[]: float = add v_0 c_0;
    v_2[]: float = mul v_0 v_1;
    ( v_2 )
    |}]
;;

let%expect_test "build_expr2" =
  (* Distinct [of_float 2.] calls are distinct values, so they are not shared. *)
  let expr =
    build_expr'
      ~f:(fun _x -> Value.O.(Value.of_float 2. * Value.of_float 2.))
      ~in_dims:[::]
  in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 2 Float)
      c_1[]: float = (Tensor 2 Float)
    v_1[]: float = mul c_1 c_0;
    ( v_1 )
    |}]
;;

let%expect_test "[Expr.map ~f:(fun _ -> ())] is a value-free structural key" =
  let structure f = build_expr' ~f ~in_dims:[::] |> Expr.map ~f:(fun _ -> ()) in
  let a = structure (fun x -> Value.O.((x * Value.of_float 3.) + Value.of_float 5.)) in
  let b = structure (fun x -> Value.O.((x * Value.of_float 7.) + Value.of_float 9.)) in
  let c = structure (fun x -> Value.O.(x * x)) in
  (* The constants are erased to (), so [a] (constants 3, 5) and [b] (constants 7, 9) are
     structurally equal, while [c] is a different program. *)
  print_endline (Expr.to_string_hum a ~value_to_string:Unit.to_string);
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = ()
      c_1[]: float = ()
    v_1[]: float = mul v_0 c_0;
    v_2[]: float = add v_1 c_1;
    ( v_2 )
    |}];
  let equal = [%compare.equal: unit Expr.t] in
  let same_hash x y = [%hash: unit Expr.t] x = [%hash: unit Expr.t] y in
  print_s [%message (equal a b : bool) (same_hash a b : bool) (equal a c : bool)];
  [%expect
    {|
    (("equal a b"     true)
     ("same_hash a b" true)
     ("equal a c"     false))
    |}]
;;

let%expect_test "a constant returned directly is hoisted into consts" =
  (* The returned constant occurs only in the return values, not in any equation, so
     [build_expr] must resolve the return values (which is what hoists the constant)
     before snapshotting [consts] - otherwise [c_0] would be referenced without appearing
     in the consts map. *)
  let expr = build_expr' ~f:(fun _x -> Value.of_float 5.) ~in_dims:[::] in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 5 Float)

    ( c_0 )
    |}]
;;

let%expect_test "shared constants are hoisted and deduplicated" =
  (* [three] is a single value reused in two ops; it is hoisted into one shared const var
     [c_0] rather than being embedded inline at each use. *)
  let three = Value.of_float 3. in
  let expr =
    build_expr' ~f:(fun x -> Value.O.((x + three) * (x + three))) ~in_dims:[::]
  in
  Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 3 Float)
    v_1[]: float = add v_0 c_0;
    v_2[]: float = add v_0 c_0;
    v_3[]: float = mul v_2 v_1;
    ( v_3 )
    |}]
;;

let%expect_test "nth_order_derivative build_expr" =
  let print ~n =
    let expr =
      build_expr' ~f:(fun x -> nth_order_derivative ~n ~f:foo ~x) ~in_dims:[::]
    in
    Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline
  in
  print ~n:0;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 3 Float)
    v_1[]: float = add v_0 c_0;
    v_2[]: float = mul v_0 v_1;
    ( v_2 )
    |}];
  print ~n:1;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 3 Float)
      c_1[]: float = (Tensor 0 Float)
      c_2[]: float = (Tensor 1 Float)
    v_1[]: float = add v_0 c_0;
    v_2[]: float = add c_2 c_1;
    v_3[]: float = mul v_0 v_1;
    v_4[]: float = mul v_0 v_2;
    v_5[]: float = mul c_2 v_1;
    v_6[]: float = add v_5 v_4;
    ( v_6 )
    |}];
  print ~n:2;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 3 Float)
      c_1[]: float = (Tensor 0 Float)
      c_2[]: float = (Tensor 1 Float)
      c_3[]: float = (Tensor 0 Float)
      c_4[]: float = (Tensor 1 Float)
      c_5[]: float = (Tensor 0 Float)
      c_6[]: float = (Tensor 0 Float)
      c_7[]: float = (Tensor 0 Float)
    v_1[]: float = add v_0 c_0;
    v_2[]: float = add c_2 c_1;
    v_3[]: float = add c_4 c_3;
    v_4[]: float = add c_6 c_5;
    v_5[]: float = mul v_0 v_1;
    v_6[]: float = mul v_0 v_2;
    v_7[]: float = mul c_2 v_1;
    v_8[]: float = add v_7 v_6;
    v_9[]: float = mul v_0 v_3;
    v_10[]: float = mul v_0 v_4;
    v_11[]: float = mul c_2 v_3;
    v_12[]: float = add v_11 v_10;
    v_13[]: float = mul c_4 v_1;
    v_14[]: float = mul c_4 v_2;
    v_15[]: float = mul c_7 v_1;
    v_16[]: float = add v_15 v_14;
    v_17[]: float = add v_13 v_9;
    v_18[]: float = add v_16 v_12;
    ( v_18 )
    |}]
;;

let%expect_test "tree definitions retain element types across staging and evaluation" =
  let mask = Value.of_tensor (Tensor.of_list Bool [ true; false ]) in
  let ids = Value.indices [: 3; 2 :] in
  let tree = Value.Tuple2.tree_of_t (mask, ids) in
  let in_tree_def = Value_tree.to_def tree in
  (match Value_tree.unflatten [ ids; mask ] ~def:in_tree_def with
   | exception Invalid_argument _ -> ()
   | _ -> failwith "swapped tensor types were accepted");
  let inputs =
    Value_tree.unflatten (Value_tree.flatten tree) ~def:in_tree_def
    |> Value.Tuple2.t_of_tree
  in
  let expr =
    build_expr
      (module Value.Tuple2)
      (module Value.Tuple2)
      ~in_tree_def
      ~f:(fun (mask, ids) ->
        Value.select ~mask ~on_true:ids ~on_false:(Value.indices [: 0; 0 :]), mask)
  in
  print_s [%sexp (List.map expr.parameters ~f:Expr.Var.shape : Shape.t list)];
  print_s [%sexp (Value_tree.Def.flatten expr.out_tree_def : Shape.t list)];
  [%expect
    {|
    (((dims (2)) (type_ Bool))
     ((dims (2)) (type_ Int64)))
    (((dims (2)) (type_ Int64))
     ((dims (2)) (type_ Bool)))
    |}];
  let selected, mask =
    eval ~f:(fun () -> eval_expr (module Value.Tuple2) (module Value.Tuple2) expr inputs)
  in
  print_s
    [%sexp
      ((Value.to_tensor_exn selected, Value.to_tensor_exn mask) : Tensor.t * Tensor.t)];
  [%expect {|
    ((3    0)
     (true false))
    |}]
;;

let%test_unit "cache keys track captured index shapes across value changes" =
  let structure indices =
    build_expr' ~in_dims:[: 4 :] ~f:(fun x ->
      Value.gather x ~dim:0 ~indices:(Value.indices indices))
    |> Expr.map ~f:(fun _ -> ())
  in
  let key = structure [: 0; 1 :] in
  let repeated = structure [: 2; 2 :] in
  [%test_eq: unit Expr.t] key repeated;
  [%test_eq: int] ([%hash: unit Expr.t] key) ([%hash: unit Expr.t] repeated);
  assert (not ([%compare.equal: unit Expr.t] key (structure [: 0 :])))
;;

let%test_unit "a trace captures constants once per typed input tree" =
  let traces = ref 0 in
  let scale = ref 2. in
  let f x =
    Int.incr traces;
    Value.scale x !scale
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let check x expected = [%test_eq: float] (run x |> Value.to_float_exn) expected in
  check (Value.of_float 3.) 6.;
  scale := 5.;
  check (Value.of_float 4.) 8.;
  check (Value.of_float32 4.0s) 20.;
  let vector = Value.of_tensor (Tensor.of_list Float [ 1.; 2. ]) in
  assert (
    Tensor.allclose (Value.to_tensor_exn (run vector)) (Tensor.of_list Float [ 5.; 10. ]));
  check (Value.of_float 1.) 2.;
  [%test_eq: int] !traces 3
;;

let%test_unit "failed traces can be retried and later calls use the new input data" =
  let attempts = ref 0 in
  let f (x, scale) =
    Int.incr attempts;
    if !attempts = 1 then invalid_arg "trace failed";
    Value.mul x scale
  in
  let run =
    Staged.unstage (Fox_jit.jit (module Value.Tuple2) (module Value) ~result:`Host ~f ())
  in
  let call scale = run (Value.of_float 2., Value.of_float scale) |> Value.to_float_exn in
  (match call 3. with
   | exception Invalid_argument _ -> ()
   | _ -> failwith "Expected the first trace to fail");
  [%test_eq: float] (call 3.) 6.;
  [%test_eq: float] (call 10.) 20.;
  [%test_eq: int] !attempts 2
;;

let%expect_test "one trace selects different executables for host and device bounds" =
  let traces = ref 0 in
  let table = Value.of_tensor (Tensor.of_list Float [ 2.; 3. ]) in
  let f indices =
    Int.incr traces;
    Value.gather table ~dim:0 ~indices
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~print_hlo:true ~f ()) in
  let check indices =
    let output = Value.to_tensor_exn (run indices) in
    assert (Tensor.allclose output (Tensor.of_list Float [ 3. ]));
    [%expect.output]
    |> String.split_lines
    |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
  in
  let host = Value.indices [: 1 :] in
  let device = Fox_jit.device_put host in
  let compilations =
    Exn.protect
      ~f:(fun () -> List.map [ host; device; host; device ] ~f:check)
      ~finally:(fun () -> Fox_jit.release device)
  in
  print_s [%sexp (!traces : int), (compilations : int list)];
  [%expect {| (1 (1 1 0 0)) |}]
;;

let%test_unit "a trace does not keep a released device capture usable" =
  let weight = Fox_jit.device_put (Value.of_float 3.) in
  let f x = Value.mul x weight in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let x = Value.of_float 2. in
  [%test_eq: float] (Value.to_float_exn (run x)) 6.;
  Fox_jit.release weight;
  match run x with
  | exception Invalid_argument message ->
    assert (String.is_substring message ~substring:"released")
  | _ -> failwith "Read a released capture"
;;

let%expect_test "nested jit cannot capture an outer parameter with the same name and \
                 shape"
  =
  let%fox outer (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox inner (y : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.add x y in
    Fox.jit ~result:`Host inner (Value.of_float 1.)
  in
  require_does_raise (fun () -> Fox.jit ~result:`Host outer (Value.of_float 10.));
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}]
;;

let%expect_test "nested jit' cannot return an outer intermediate as its own" =
  let jit f = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let outer x =
    let squared = Value.mul x x in
    jit
      (fun y ->
        ignore (Value.add y y : Value.t);
        squared)
      (Value.of_float 1.)
  in
  require_does_raise (fun () -> jit outer (Value.of_float 10.));
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}]
;;

let%expect_test "a value that escaped a completed trace cannot be captured or read" =
  let saved = Set_once.create () in
  let f x =
    Set_once.set_exn saved ~here:[%here] x;
    x
  in
  ignore (build_expr' ~f ~in_dims:[::] : Value.t Expr.t);
  let x = Set_once.get_exn saved in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f:(fun y -> Value.add x y) ()) in
  require_does_raise (fun () -> run (Value.of_float 1.));
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  require_does_raise (fun () -> Value.to_tensor_exn x);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  let identity = Staged.unstage (Fox_jit.jit' ~result:`Host ~f:Fn.id ()) in
  ignore (identity (Value.of_float 2.) : Value.t);
  require_does_raise (fun () -> identity x);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}]
;;

let%expect_test "interpreting a trace can use values from the surrounding transformation" =
  let f x =
    let expr = build_expr' ~f:(fun y -> Value.mul x y) ~in_dims:[::] in
    eval_expr' expr (Value.of_float 5.)
  in
  let x = Value.of_float 2. in
  eval ~f:(fun () ->
    let value, tangent = jvp' ~f ~primal:x ~tangent:(Value.of_float 1.) in
    let gradient = grad' ~f ~x in
    let interpreted = eval_expr' (build_expr' ~f ~in_dims:[::]) x in
    print_s
      [%message
        (value : Value.t) (tangent : Value.t) (gradient : Value.t) (interpreted : Value.t)]);
  [%expect
    {|
    ((value       (Tensor 10 Float))
     (tangent     (Tensor 5  Float))
     (gradient    (Tensor 5  Float))
     (interpreted (Tensor 10 Float)))
    |}]
;;
