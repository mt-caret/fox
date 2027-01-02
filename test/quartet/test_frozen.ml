open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let impulse =
  Tensor.init Bfloat16 ~dims:[: 128; 128 :] ~f:(fun ix ->
    Bfloat16.of_float (if ix.:(0) = 0 && ix.:(1) = 0 then 1. else 0.))
  |> Value.of_tensor
;;

let key = Value.of_i64 #42L

let%expect_test "a trainable scalar head over a frozen Quartet projection" =
  let%fox head (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    (* Transform a captured input under AD. The single nonzero feature is -1. *)
    let features = (Fox_quartet.linear [@fox]) ~key ~weight:impulse (Value.neg impulse) in
    let coefficient = Value.cast (Value.sum features) Float in
    Value.O.(coefficient * x * x)
  in
  let x = Value.of_float 3. in
  let gradient = Fox.jit ~result:`Host (Fox.grad head) x in
  print_s [%sexp (gradient : Value.t)];
  [%expect {| (Tensor -6 Float) |}];
  let ~value, ~cotangent =
    Fox.jit ~result:`Host (Fox.vjp head) x ~cotangents:(Value.of_float 2.)
  in
  print_s [%message (value : Value.t) (cotangent : Value.t)];
  [%expect
    {|
    ((value     (Tensor -9  Float))
     (cotangent (Tensor -12 Float)))
    |}];
  let%fox directional (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let _, push = linearize' ~f:(head [@fox]) ~primals:x in
    push (Value.of_float 2.)
  in
  let tangent = Fox.jit ~result:`Host directional x in
  print_s [%sexp (tangent : Value.t)];
  [%expect {| (Tensor -12 Float) |}]
;;

let show_products f =
  let in_tree_def = Value_tree.Def.leaf_of_shape (Value.shape impulse) in
  let trace = Fox.Fn.trace f ~in_tree_def in
  let name = function
    | Expr.Atom.Var var -> var.name
    | Value _ -> "constant"
  in
  List.iter trace.equations ~f:(fun eq ->
    printf "%s = %s\n" eq.var.name (Op.to_string eq.op ~f:name))
;;

let%expect_test "a single active operand keeps its Quartet pullback" =
  let%fox project
    ~(wrt : ([ `Input | `Weight ][@static]))
    (x : (Value.t[@shape [ n; n ]]))
    : (Value.t[@shape [ n; n ]])
    =
    let linear = (Fox_quartet.linear [@fox]) ~key in
    match wrt with
    | `Input -> linear ~weight:impulse x
    | `Weight -> linear ~weight:x impulse
  in
  let show wrt =
    let%fox grad (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
      let ~value:_, ~cotangent = (Fox.vjp (project ~wrt) [@fox]) x ~cotangents:impulse in
      cotangent
    in
    show_products grad;
    let gradient = Fox.jit ~result:`Host grad impulse in
    let value = Tensor.get_exn Bfloat16 (Value.to_tensor_exn gradient) [: 0; 0 :] in
    print_s [%sexp (Bfloat16.to_float value : float)]
  in
  show `Input;
  [%expect
    {|
    v_1 = (Fox_quartet.linear ())(v_0, c_0, c_1)
    v_2 = (Fox_quartet.linear_pullback Input)(c_0, c_0, c_1)
    0.99609375
    |}];
  show `Weight;
  [%expect
    {|
    v_1 = (Fox_quartet.linear ())(c_0, v_0, c_1)
    v_2 = (Fox_quartet.linear_pullback Weight)(c_0, c_0, c_1)
    0.99609375
    |}]
;;

let%expect_test "Save_products reuses the forward projection" =
  let%fox squared (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
    let y = (Fox_quartet.linear [@fox]) ~key ~weight:x x in
    Value.mul y y
  in
  let show policy =
    let%fox grad (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
      let ~value:_, ~cotangent =
        (Fox.vjp (Fox.remat ~policy squared) [@fox]) x ~cotangents:impulse
      in
      cotangent
    in
    show_products grad
  in
  show `Recompute;
  [%expect
    {|
    v_1 = (Fox_quartet.linear ())(v_0, v_0, c_0)
    v_2 = mul v_1 v_1
    v_3 = (Fox_quartet.linear ())(v_0, v_0, c_0)
    v_4 = mul v_3 c_1
    v_5 = mul v_3 c_1
    v_6 = add v_4 v_5
    v_7 = (Fox_quartet.linear_pullback Weight)(v_6, v_0, c_0)
    v_8 = (Fox_quartet.linear_pullback Input)(v_6, v_0, c_0)
    v_9 = add v_8 v_7
    |}];
  show `Save_products;
  [%expect
    {|
    v_1 = (Fox_quartet.linear ())(v_0, v_0, c_0)
    v_2 = mul v_1 v_1
    v_3 = mul v_1 c_1
    v_4 = mul v_1 c_1
    v_5 = add v_3 v_4
    v_6 = (Fox_quartet.linear_pullback Weight)(v_5, v_0, c_0)
    v_7 = (Fox_quartet.linear_pullback Input)(v_5, v_0, c_0)
    v_8 = add v_7 v_6
    |}]
;;

let%expect_test "the stochastic pullback supports first-order reverse mode only" =
  let%fox project (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
    (Fox_quartet.linear [@fox]) ~key ~weight:x x
  in
  require_does_raise (fun () -> Fox.jit (Fox.jvp project) impulse ~tangents:impulse);
  [%expect
    {|
    ("Missing primitive implementation"
      (primitive (Fox_quartet.linear ()))
      (backend "primitive JVP"))
    |}];
  let%fox second (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape []]) =
    let ~value:_, ~cotangent = (Fox.vjp project [@fox]) x ~cotangents:impulse in
    Value.sum cotangent
  in
  require_does_raise (fun () -> Fox.jit (Fox.grad second) impulse);
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (\"Missing primitive implementation\"\n   (primitive (Fox_quartet.linear_pullback Weight))\n   (backend \"primitive JVP\")))\n (expr  \"a_0[128,128]: bfloat16 ->\\\n       \\np_0 = call(a_0, a_0);\\\n       \\n( p_0 )\"))"
     ("Missing primitive implementation"
       (primitive (Fox_quartet.linear_pullback Weight))
       (backend "primitive JVP")))
    |}]
;;
