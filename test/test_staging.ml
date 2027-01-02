open! Core
open! Expect_test_helpers_core
open! Fox_core

let%expect_test "tensor trees traverse siblings by name, including empty branches" =
  let module Tree = Value_tree in
  let leaf x = Tree.of_value (Value.of_float x) in
  let tree =
    Tree.node
      (String.Map.of_alist_exn
         [ "z", Tree.pair (leaf 3.) (leaf 4.)
         ; "2", leaf 2.
         ; "absent", Tree.of_option None
         ; "10", Tree.of_option (Some (leaf 1.))
         ])
  in
  let def = Tree.to_def tree in
  let values = Tree.flatten tree in
  print_s [%sexp (values : Value.t list)];
  [%expect
    {|
    ((Tensor 1 Float)
     (Tensor 2 Float)
     (Tensor 3 Float)
     (Tensor 4 Float))
    |}];
  let rebuilt =
    eval ~f:(fun () -> Tree.unflatten (List.rev values) ~def |> Tree.map ~f:Value.neg)
  in
  let pair = Tree.get_exn rebuilt "z" in
  let first = Tree.get_exn pair "fst" |> Tree.to_value_exn in
  let other =
    Tree.get_exn rebuilt "10"
    |> Tree.to_option_exn
    |> Option.value_exn
    |> Tree.to_value_exn
  in
  print_s [%message (first : Value.t) (other : Value.t)];
  [%expect {|
    ((first (Tensor -2 Float))
     (other (Tensor -4 Float)))
    |}];
  require_does_raise (fun () -> Tree.unflatten (List.tl_exn values) ~def);
  [%expect {| ("Expected singleton leaf value" (values ())) |}];
  let scalar = Tree.Def.leaf ~dims:[::] in
  require_does_raise (fun () -> Tree.unflatten [ first; other ] ~def:scalar);
  [%expect
    {|
    ("Expected singleton leaf value" (
      values (
        (Tensor -2 Float)
        (Tensor -4 Float))))
    |}];
  require_does_raise (fun () -> Tree.unflatten (values @ [ Value.of_float 5. ]) ~def);
  [%expect
    {| ("Values remaining after unflattening" (remaining_values ((Tensor 5 Float)))) |}]
;;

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

let%expect_test "a frozen broadcast adds only scalar constants to a gradient" =
  let%fox loss (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let bias = Value.broadcast (Value.of_float 0.5) ~dims:(Value.dims x) in
    Value.sum (Value.mul (Value.add x bias) bias)
  in
  let in_tree_def = Value.tree_def ~dims:[: 8192 :] in
  let expr = Fox.Fn.trace (Fox.grad loss) ~in_tree_def in
  let shapes =
    Map.data expr.consts
    |> List.map ~f:Value.shape
    |> List.dedup_and_sort ~compare:Shape.compare
  in
  print_s [%sexp (shapes : Shape.t list)];
  [%expect {| (((dims ()) (type_ Float))) |}]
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
    v_1[]: float = add v_0 c_0;
    v_2[]: float = add c_2 c_1;
    v_3[]: float = add c_4 c_3;
    v_4[]: float = mul v_0 v_1;
    v_5[]: float = mul v_0 v_2;
    v_6[]: float = mul c_2 v_1;
    v_7[]: float = add v_6 v_5;
    v_8[]: float = mul v_0 v_3;
    v_9[]: float = mul v_0 c_5;
    v_10[]: float = mul c_2 v_3;
    v_11[]: float = add v_10 v_9;
    v_12[]: float = mul c_4 v_1;
    v_13[]: float = mul c_4 v_2;
    v_14[]: float = mul c_6 v_1;
    v_15[]: float = add v_14 v_13;
    v_16[]: float = add v_12 v_8;
    v_17[]: float = add v_15 v_11;
    ( v_17 )
    |}]
;;

let%expect_test "tree definitions retain element types across staging and evaluation" =
  let mask = Value.of_tensor (Tensor.of_list Bool [ true; false ]) in
  let ids = Value.indices [: 3; 2 :] in
  let tree = Value.Tuple2.tree_of_t (mask, ids) in
  let in_tree_def = Value_tree.to_def tree in
  require_does_raise (fun () -> Value_tree.unflatten [ ids; mask ] ~def:in_tree_def);
  [%expect
    {|
    (Invalid_argument
     "(\"Value_tree.unflatten: unexpected tensor shape\"\n (expected ((dims (2)) (type_ Bool))) (actual ((dims (2)) (type_ Int64))))")
    |}];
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

let%expect_test "cache keys track captured index shapes across value changes" =
  let structure indices =
    build_expr' ~in_dims:[: 4 :] ~f:(fun x ->
      Value.gather x ~dim:0 ~indices:(Value.indices indices))
    |> Expr.map ~f:(fun _ -> ())
  in
  let key = structure [: 0; 1 :] in
  let repeated = structure [: 2; 2 :] in
  let equal = [%compare.equal: unit Expr.t] in
  let same_hash = [%hash: unit Expr.t] key = [%hash: unit Expr.t] repeated in
  let shorter = structure [: 0 :] in
  print_s
    [%message (equal key repeated : bool) (same_hash : bool) (equal key shorter : bool)];
  [%expect
    {|
    (("equal key repeated" true)
     (same_hash            true)
     ("equal key shorter"  false))
    |}]
;;

let%expect_test "a trace captures constants once per typed input tree" =
  let traces = ref 0 in
  let scale = ref 2. in
  let f x =
    Int.incr traces;
    Value.scale x !scale
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let show x =
    let y = run x in
    print_s [%message (x : Value.t) (y : Value.t) ~traces:(!traces : int)]
  in
  show (Value.of_float 3.);
  [%expect {|
    ((x (Tensor 3 Float))
     (y (Tensor 6 Float))
     (traces 1))
    |}];
  scale := 5.;
  show (Value.of_float 4.);
  [%expect {|
    ((x (Tensor 4 Float))
     (y (Tensor 8 Float))
     (traces 1))
    |}];
  show (Value.of_float32 4.0s);
  [%expect
    {|
    ((x (Tensor 4  Float32))
     (y (Tensor 20 Float32))
     (traces 2))
    |}];
  show (Value.of_tensor (Tensor.of_list Float [ 1.; 2. ]));
  [%expect
    {|
    ((x (Tensor (1 2) (dims (2)) (type_ Float)))
     (y (Tensor (5 10) (dims (2)) (type_ Float)))
     (traces 3))
    |}];
  show (Value.of_float 1.);
  [%expect {|
    ((x (Tensor 1 Float))
     (y (Tensor 2 Float))
     (traces 3))
    |}]
;;

let%expect_test "failed traces can be retried and later calls use the new input data" =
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
  require_does_raise (fun () -> call 3.);
  [%expect {| (Invalid_argument "trace failed") |}];
  let first = call 3. in
  let second = call 10. in
  print_s [%message (first : float) (second : float) ~attempts:(!attempts : int)];
  [%expect {|
    ((first    6)
     (second   20)
     (attempts 2))
    |}]
;;

let%expect_test "a broadcast divisor keeps the rounding barrier scalar" =
  let f x =
    let divisor = Value.broadcast (Value.of_float 49.) ~dims:(Value.dims x) in
    Value.div x divisor
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~print_hlo:true ~f ()) in
  let x = Value.of_tensor (Tensor.of_list Float [ 49.; 98. ]) in
  let result = run x in
  let barriers =
    String.split_lines [%expect.output]
    |> List.filter ~f:(String.is_substring ~substring:" opt-barrier(")
  in
  let scalar_barriers =
    List.map barriers ~f:(String.is_substring ~substring:"f64[] opt-barrier(")
  in
  print_s [%message (result : Value.t) (scalar_barriers : bool list)];
  [%expect
    {| ((result (Tensor (1 2) (dims (2)) (type_ Float))) (scalar_barriers (true))) |}]
;;

let%expect_test "a cached weight never takes the donation slot of the fresh upload" =
  let transfers = Fox_jit.Transfers.create () in
  let x = Value.of_tensor (Tensor.zeros ~dims:[: 256 :]) in
  let w = Value.of_tensor (Tensor.zeros ~dims:[: 256 :]) in
  let run = Staged.unstage (Fox_jit.jit' ~transfers ~result:`Host ~f:(Value.add w) ()) in
  for _ = 1 to 2 do
    ignore (run x : Value.t)
  done;
  print_s
    [%message
      ""
        ~uploads:(Fox_jit.Transfers.uploads transfers : int)
        ~donations:(Fox_jit.Transfers.donations transfers : int)];
  [%expect {|
    ((uploads   3)
     (donations 2))
    |}]
;;

let%expect_test "retracing can donate a fresh upload of a captured weight" =
  let transfers = Fox_jit.Transfers.create () in
  let weight = Value.of_tensor (Tensor.zeros ~dims:[: 256 :]) in
  let run =
    Fox_jit.jit' ~transfers ~retrace:true ~result:`Host ~f:(fun _ -> Value.neg weight) ()
    |> Staged.unstage
  in
  for _ = 1 to 2 do
    ignore (run (Value.of_float 0.) : Value.t)
  done;
  print_s [%message "" ~donations:(Fox_jit.Transfers.donations transfers : int)];
  [%expect {| (donations 2) |}]
;;

let%expect_test "repeated uses of a captured literal share one builder constant" =
  let bias = Value.of_float 3. in
  let f x = Value.add (Value.mul x bias) bias in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~print_hlo:true ~f ()) in
  let result = run (Value.of_float 2.) in
  let literals =
    [%expect.output]
    |> String.split_lines
    |> List.count ~f:(String.is_substring ~substring:" constant(")
  in
  print_s [%message (result : Value.t) (literals : int)];
  [%expect {| ((result (Tensor 9 Float)) (literals 1)) |}]
;;

let%expect_test "host and proven uploads reuse an executable, computed IDs need checks" =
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
  let computed = Staged.unstage (Fox_jit.jit' ~f:Fn.id ()) device in
  let compilations =
    Exn.protect
      ~f:(fun () -> List.map [ host; device; computed; host; device; computed ] ~f:check)
      ~finally:(fun () -> List.iter [ device; computed ] ~f:Fox_jit.release)
  in
  print_s [%sexp (!traces : int), (compilations : int list)];
  [%expect {| (1 (1 0 1 0 0 0)) |}]
;;

let%expect_test "a trace does not keep a released device capture usable" =
  let weight = Fox_jit.device_put (Value.of_float 3.) in
  let f x = Value.mul x weight in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let x = Value.of_float 2. in
  print_s [%sexp (run x : Value.t)];
  [%expect {| (Tensor 6 Float) |}];
  Fox_jit.release weight;
  require_does_raise (fun () -> run x);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}]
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
    let ~value, ~tangent = jvp' ~f ~primal:x ~tangent:(Value.of_float 1.) in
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
