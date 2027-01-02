open! Core
open! Fox_core
open! Expect_test_helpers_core

let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let matrix xs = Value.of_tensor (Tensor.of_list2_exn Float xs)

let check actual expected =
  if not
       (Tensor.allclose
          ~equal_nan:true
          (Value.to_tensor_exn actual)
          (Value.to_tensor_exn expected))
  then raise_s [%message (expected : Value.t) (actual : Value.t)]
;;

let show_pair ~eager ~jit =
  check jit eager;
  print_s [%sexp (jit : Value.t)]
;;

let%expect_test "a tied embedding matrix receives gradients from repeated row lookups" =
  let weight = matrix [ [ 0.; 1. ]; [ 2.; 3. ] ] in
  let indices = Value.indices [: 0; 1; 0 :] in
  let gradient =
    eval ~f:(fun () ->
      grad' ~x:weight ~f:(fun weight ->
        (Fox_nn.embedding [@fox]) ~weight indices |> Value.sum))
  in
  print_s [%sexp (Value.to_tensor_exn gradient : Tensor.t)];
  [%expect {|
    ((2 2)
     (1 1))
    |}]
;;

let%expect_test "a two-key window slides past its first two positions" =
  let x = vector [ 2.; 6.; 16.; 16. ] in
  let cotangents = vector [ 1.; 2.; 6.; 4. ] in
  let query = Value.of_tensor (Tensor.zeros ~dims:[: 4; 1 :]) in
  let run window =
    let%fox average (x : (Value.t[@shape [ 4 ]])) : (Value.t[@shape [ 4 ]]) =
      let value = Value.reshape x ~dims:[: 4; 1 :] in
      (Fox_nn.scaled_dot_product_attention ~causal:true ~window () [@fox])
        ~query
        ~key:query
        ~value
      |> Value.reshape ~dims:[: 4 :]
    in
    let ~value, ~cotangent = Fox.jit ~result:`Host (Fox.vjp average) x ~cotangents in
    check value (eval ~f:(fun () -> (average [@fox]) x));
    print_s
      [%message
        ""
          ~values:(Value.to_tensor_exn value : Tensor.t)
          ~pullback:(Value.to_tensor_exn cotangent : Tensor.t)]
  in
  run 1;
  [%expect {|
    ((values   (2 6 16 16))
     (pullback (1 2 6  4)))
    |}];
  run 2;
  [%expect {|
    ((values   (2 4 11 16))
     (pullback (2 4 5  2)))
    |}];
  run 6;
  [%expect {|
    ((values   (2 4 8 10))
     (pullback (5 4 3 1)))
    |}]
;;

let%expect_test "causal attention shares a mask but respects per-head values" =
  let dims = [: 1; 2; 2; 1 :] in
  let query = Value.of_tensor (Tensor.zeros ~dims) in
  let attention = Fox_nn.scaled_dot_product_attention ~causal:true () in
  let run = Fox.jit ~result:`Host attention in
  let reshape xs = Tensor.reshape (Tensor.of_list Float xs) ~dims |> Value.of_tensor in
  let x = reshape [ 2.; 4.; -5.; 1. ] in
  show_pair
    ~eager:(eval ~f:(fun () -> (attention [@fox]) ~query ~key:query ~value:x))
    ~jit:(run ~query ~key:query ~value:x);
  [%expect
    {|
    (Tensor
      ((
        ((2)  (3))
        ((-5) (-2))))
      (dims (1 2 2 1))
      (type_ Float))
    |}]
;;

let%expect_test "linear and layer norm validate their feature dimensions" =
  let x = vector [ 2.; 4. ] in
  let invalid f = require_does_raise (fun () -> eval ~f) in
  invalid (fun () -> (Fox_nn.linear () [@fox]) ~weight:x x);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function linear" (
      "Fox rank mismatch"
      (path weight)
      (prefix ())
      (expected (
        (Var inputs)
        (Var outputs)))
      (actual (2))))
    |}];
  invalid (fun () -> (Fox_nn.layer_norm () [@fox]) ~bias:(vector [ 1. ]) x);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function layer_norm"
     ("Fox shape mismatch"
       (path x)
       (axis 0)
       (dim (Var width))
       (expected 1)
       (actual   2)))
    |}]
;;

let%expect_test "the ReLU gradient is zero at and below zero" =
  let gradient =
    eval ~f:(fun () ->
      grad' ~x:(vector [ -1.; 0.; 1. ]) ~f:(fun x -> (Fox_nn.relu [@fox]) x |> Value.sum))
  in
  print_s [%message "" ~relu_gradient:(Value.to_tensor_exn gradient : Tensor.t)];
  [%expect {| (relu_gradient (0 0 1)) |}]
;;

let%expect_test "linear uses one matrix product across all leading dimensions" =
  let weight = matrix [ [ 1.; 0.; 1. ]; [ 0.; 2.; 1. ] ] in
  let f x = (Fox_nn.linear () [@fox]) ~weight x in
  let expr = build_expr' ~f ~in_dims:[: 2; 3; 4; 2 :] in
  let products =
    List.filter_map expr.equations ~f:(fun eq ->
      match eq.op with
      | Matmul _ -> Some (List.map (Op.to_list eq.op) ~f:Expr.Atom.dims)
      | _ -> None)
  in
  print_s [%sexp (products : int iarray list list)];
  [%expect {|
    ((
      (24 2)
      (2  3)))
    |}]
;;

let%expect_test "linear restores leading axes and sums shared parameter gradients" =
  let module Input = Treeable.Tuple2 (Value) (Value.Tuple2) in
  let module Out = Treeable.Tuple2 (Value) (Input) in
  let reshape dims xs =
    Tensor.reshape (Tensor.of_list Float xs) ~dims |> Value.of_tensor
  in
  let dims = [: 2; 1; 2; 2 :] in
  let x = reshape dims [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ] in
  let weight = matrix [ [ 1.; 0.; 1. ]; [ 0.; 2.; 1. ] ] in
  let bias = vector [ 1.; 2.; -1. ] in
  let f primals =
    let f (x, (weight, bias)) = (Fox_nn.linear () [@fox]) ~weight ~bias x in
    let y, pullback = vjp (module Input) (module Value) ~f ~primals in
    y, pullback (Value.broadcast (Value.of_float 1.) ~dims:(Value.dims y))
  in
  let run =
    Fox_jit.jit (module Input) (module Out) ~result:`Host ~f () |> Staged.unstage
  in
  let inputs = x, (weight, bias) in
  let y, (dx, (dw, db)) = run inputs in
  let y', (dx', (dw', db')) = eval ~f:(fun () -> f inputs) in
  check y y';
  check dx dx';
  check dw dw';
  check db db';
  print_s [%message (y : Value.t) (dx : Value.t) (dw : Value.t) (db : Value.t)];
  [%expect
    {|
    ((y (
       Tensor
       ((((2 6  2)  (4 10 6)))
        (((6 14 10) (8 18 14))))
       (dims (2 1 2 3))
       (type_ Float)))
     (dx (
       Tensor
       ((((2 3) (2 3)))
        (((2 3) (2 3))))
       (dims (2 1 2 2))
       (type_ Float)))
     (dw (
       Tensor
       ((16 16 16)
        (20 20 20))
       (dims (2 3))
       (type_ Float)))
     (db (Tensor (4 4 4) (dims (3)) (type_ Float))))
    |}]
;;

let%expect_test "linear supports vectors, matrices and empty dimensions" =
  let zeros dims = Value.of_tensor (Tensor.zeros ~dims) in
  let f (x, weight) = (Fox_nn.linear () [@fox]) ~weight x in
  let run =
    Fox_jit.jit (module Value.Tuple2) (module Value) ~result:`Host ~f () |> Staged.unstage
  in
  let show ~dims ~weight =
    let inputs = zeros dims, zeros weight in
    let y = run inputs in
    let eager = eval ~f:(fun () -> f inputs) in
    let expected = Tensor.zeros ~dims:(Value.dims y) in
    List.iter [ y; eager ] ~f:(fun result ->
      require (Tensor.allclose (Value.to_tensor_exn result) expected));
    print_s
      [%message
        (dims : int iarray) (weight : int iarray) ~output:(Value.dims y : int iarray)]
  in
  show ~dims:[: 2 :] ~weight:[: 2; 3 :];
  [%expect {| ((dims (2)) (weight (2 3)) (output (3))) |}];
  show ~dims:[: 4; 2 :] ~weight:[: 2; 3 :];
  [%expect {|
    ((dims   (4 2))
     (weight (2 3))
     (output (4 3)))
    |}];
  show ~dims:[: 2; 0; 2 :] ~weight:[: 2; 3 :];
  [%expect {| ((dims (2 0 2)) (weight (2 3)) (output (2 0 3))) |}];
  show ~dims:[: 2; 4; 0 :] ~weight:[: 0; 3 :];
  [%expect {| ((dims (2 4 0)) (weight (0 3)) (output (2 4 3))) |}];
  show ~dims:[: 2; 4; 2 :] ~weight:[: 2; 0 :];
  [%expect {| ((dims (2 4 2)) (weight (2 0)) (output (2 4 0))) |}]
;;

let%expect_test "linear and both attention products preserve their requested precision" =
  let weight = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let f x =
    let x = (Fox_nn.linear ~precision:`High () [@fox]) ~weight x in
    (Fox_nn.scaled_dot_product_attention ~precision:`Highest () [@fox])
      ~query:x
      ~key:x
      ~value:x
  in
  let expr = build_expr' ~f ~in_dims:[: 2; 3; 2 :] in
  let products =
    List.filter_map expr.equations ~f:(fun eq ->
      match eq.op with
      | Matmul { precision; lhs = _; rhs = _; out_type = _ } -> Some precision
      | _ -> None)
  in
  print_s [%sexp (products : Matmul_precision.t list)];
  [%expect {| (High Highest Highest) |}]
;;

let%expect_test "direct tanh GELU and its derivative agree with the sigmoid formula" =
  let x = vector [ -2.; 0.; 2. ] in
  let tangents = vector [ 1.; 1.; 1. ] in
  let run f = Fox.jit ~result:`Host (Fox.jvp f) x ~tangents in
  let ~value:expected, ~tangent:derivative = run (Fox_nn.gelu ()) in
  let ~value, ~tangent = run Fox_nn.gelu_tanh in
  let show x =
    Value.to_typed_tensor_exn Float x
    |> Tensor.Typed.map Float ~f:(Float.round_decimal ~decimal_digits:6)
    |> Tensor.of_typed
    |> fun x -> print_s [%sexp (x : Tensor.t)]
  in
  check value expected;
  show value;
  [%expect {| (-0.045402 0 1.954598) |}];
  check tangent derivative;
  show tangent;
  [%expect {| (-0.086099 0.5 1.086099) |}]
;;

let%expect_test "tanh GELU derivatives saturate before the cubic term overflows" =
  let push = Fox.jit ~result:`Host (Fox.jvp (Fox.grad Fox_nn.gelu_tanh)) in
  let show x =
    let ~value, ~tangent = push (Value.of_float x) ~tangents:(Value.of_float 1.) in
    (* Compare zero derivatives independent of their sign bit. *)
    let scalar x = Value.to_float_exn x +. 0. in
    print_s [%message "" ~d1:(scalar value : float) ~d2:(scalar tangent : float)]
  in
  show (-1e200);
  [%expect {|
    ((d1 0)
     (d2 0))
    |}];
  show 1e200;
  [%expect {|
    ((d1 1)
     (d2 0))
    |}];
  show Float.neg_infinity;
  [%expect {|
    ((d1 0)
     (d2 0))
    |}];
  show Float.infinity;
  [%expect {|
    ((d1 1)
     (d2 0))
    |}];
  show Float.nan;
  [%expect {|
    ((d1 NAN)
     (d2 NAN))
    |}]
;;

let%expect_test "exact and approximate GELU and SiLU" =
  let x = Value.of_float 2. in
  let show activation =
    let value = Fox.jit ~result:`Host activation x |> Value.to_float_exn in
    printf "%.10f\n" value
  in
  show (Fox_nn.gelu ());
  [%expect {| 1.9545976941 |}];
  show (Fox_nn.gelu ~approximate:false ());
  [%expect {| 1.9544997361 |}];
  show Fox_nn.silu;
  [%expect {| 1.7615941560 |}]
;;

let%expect_test "SwiGLU activates the gate and differentiates both projections" =
  let gate = vector [ -2.; 0.; 2. ] in
  let up = vector [ 3.; 4.; -5. ] in
  let cotangents = vector [ 1.; 2.; -1. ] in
  let run = Fox.jit ~result:`Host (Fox.vjp Fox_nn.swiglu) in
  let ~value, ~cotangent:(~gate:dgate, ~up:dup) = run ~gate ~up ~cotangents in
  check value (eval ~f:(fun () -> (Fox_nn.swiglu [@fox]) ~gate ~up));
  let rounded x =
    let t = Value.to_typed_tensor_exn Float x in
    List.init (Tensor.Typed.length t) ~f:(fun i ->
      Tensor.Typed.get t [: i :] |> Float.round_decimal ~decimal_digits:6)
  in
  print_s [%message "" ~output:(rounded value : float list)];
  [%expect {| (output (-0.715218 0 -8.807971)) |}];
  print_s
    [%message "" ~dgate:(rounded dgate : float list) ~dup:(rounded dup : float list)];
  [%expect
    {|
    ((dgate (-0.272353 4 5.453921))
     (dup   (-0.238406 0 -1.761594)))
    |}]
;;

let%expect_test "ReLU propagates NaNs in Float32 while the tangent stays zero" =
  let x = Value.of_float ~type_:Float32 Float.nan in
  let run = Fox.jit ~result:`Host Fox_nn.relu in
  show_pair ~eager:(eval ~f:(fun () -> (Fox_nn.relu [@fox]) x)) ~jit:(run x);
  [%expect {| (Tensor NAN Float32) |}];
  let grad = Fox.jit ~result:`Host (Fox.grad Fox_nn.relu) in
  print_s [%message "" ~gradient:(grad x : Value.t)];
  [%expect {| (gradient (Tensor 0 Float32)) |}]
;;

let%expect_test "layer norm normalizes the final axis and validates epsilon at input \
                 precision"
  =
  let x = matrix [ [ 1.; 3. ]; [ -4.; -4. ] ] in
  let norm = Fox_nn.layer_norm ~eps:3. () in
  let run = Fox.jit ~result:`Host norm in
  show_pair ~eager:(eval ~f:(fun () -> (norm [@fox]) x)) ~jit:(run x);
  [%expect
    {|
    (Tensor
      ((-0.5 0.5)
       (0    0))
      (dims (2 2))
      (type_ Float))
    |}];
  let x =
    Value.of_float ~type_:Float32 0.
    |> fun x -> eval ~f:(fun () -> Value.broadcast x ~dims:[: 2 :])
  in
  List.iter [ 1e-46; 1e39 ] ~f:(fun eps ->
    require_does_raise (fun () ->
      eval ~f:(fun () -> (Fox_nn.layer_norm ~eps () [@fox]) x));
    [%expect
      {| (Invalid_argument "Fox_nn.layer_norm: eps must be finite and positive") |}])
;;

let%expect_test "cross attention scales logits by the square root of key depth" =
  let query = matrix [ [ 1.; 1. ] ] in
  let key = matrix [ [ 0.; 0. ]; [ Float.sqrt 2.; 0. ] ] in
  let value = matrix [ [ 0. ]; [ 1. ] ] in
  let run = Fox.jit ~result:`Host (Fox_nn.scaled_dot_product_attention ()) in
  let result = run ~query ~key ~value |> Value.to_tensor_exn in
  printf "%.11f\n" (Tensor.get_exn Float result [: 0; 0 :]);
  [%expect {| 0.73105857863 |}]
;;

let%expect_test "linear keeps Float32 products and bias for Bfloat16 matrices and batches"
  =
  let values dims =
    Tensor.of_list Bfloat16 (List.map [ 1.; 1.015625 ] ~f:Bfloat16.of_float)
    |> Tensor.reshape ~dims
    |> Value.of_tensor
  in
  let weight = values [: 2; 1 :] in
  let bias = Value.of_tensor (Tensor.of_list Float32 [ 0.5s ]) in
  let linear = Fox_nn.linear ~out_type:(T Float32) () in
  let run = Fox.jit ~result:`Host linear in
  let show dims =
    let x = values dims in
    show_pair
      ~eager:(eval ~f:(fun () -> (linear [@fox]) ~bias ~weight x))
      ~jit:(run ~bias ~weight x)
  in
  show [: 1; 2 :];
  [%expect {| (Tensor ((2.53149414)) (dims (1 1)) (type_ Float32)) |}];
  show [: 1; 1; 2 :];
  [%expect {| (Tensor (((2.53149414))) (dims (1 1 1)) (type_ Float32)) |}]
;;

let%expect_test "layer norm and its gradient at a non-power-of-two width" =
  let input = matrix [ [ 1.; 2.; 4. ]; [ -5.; 0.; 5. ] ] in
  let norm = Fox_nn.layer_norm () in
  let%fox loss (x : (Value.t[@shape [ rows; columns ]])) : (Value.t[@shape []]) =
    Value.sum (Value.mul x ((norm [@fox]) x))
  in
  let%fox both (x : (Value.t[@shape [ rows; columns ]]))
    : y:(Value.t[@shape [ rows; columns ]]) * dx:(Value.t[@shape [ rows; columns ]])
    =
    ~y:((norm [@fox]) x), ~dx:((Fox.grad loss [@fox]) x)
  in
  let run = Fox.jit ~result:`Host both in
  let ~y, ~dx = run input in
  let ~y:expected_y, ~dx:expected_dx = eval ~f:(fun () -> (both [@fox]) input) in
  check y expected_y;
  check dx expected_dx;
  let rounded v =
    Value.to_typed_tensor_exn Float v
    |> Tensor.Typed.map Float ~f:(Float.round_decimal ~decimal_digits:5)
    |> Tensor.of_typed
  in
  print_s [%message (rounded y : Tensor.t) (rounded dx : Tensor.t)];
  [%expect
    {|
    (("rounded y" (
       (-1.06904 -0.26726 1.3363)
       (-1.22474 0        1.22474)))
     ("rounded dx" (
       (-1.06905 -0.26726 1.33631)
       (-1.22475 0        1.22475))))
    |}]
;;

let%expect_test "attention rounds Bfloat16 probabilities after the softmax" =
  let column xs =
    Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float)
    |> Tensor.reshape ~dims:[: List.length xs; 1 :]
    |> Value.of_tensor
  in
  let query = column [ 1. ] in
  let key = column [ 0.; -0.25 ] in
  let attention = Fox_nn.attention_weights () in
  let eager = eval ~f:(fun () -> (attention [@fox]) ~query ~key) in
  let run = Fox.jit ~result:`Host attention in
  let jit = run ~query ~key in
  print_s [%message (eager : Value.t) (jit : Value.t)];
  [%expect
    {|
    ((eager (Tensor ((0.5625 0.4375)) (dims (1 2)) (type_ Bfloat16)))
     (jit (Tensor ((0.5625 0.4375)) (dims (1 2)) (type_ Bfloat16))))
    |}]
;;

let%expect_test "grouped attention selects an explicit CUDA implementation" =
  let x =
    Tensor.Typed.create Bfloat16 ~dims:[: 1; 13; 2; 64 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  let query = x
  and key = x
  and value = x in
  let attention = Fox_nn.fused_grouped_causal_attention () in
  require_does_raise (fun () -> eval ~f:(fun () -> (attention [@fox]) ~query ~key ~value));
  [%expect {| (Invalid_argument "Fox.fused_grouped_attention: requires a CUDA jit") |}];
  let document_starts =
    Tensor.init Bool ~dims:[: 1; 13 :] ~f:(fun i -> i.:(1) = 8) |> Value.of_tensor
  in
  let run = Fox.jit (Fox_nn.fused_document_attention ~slots_per_row:2 ()) in
  require_does_raise (fun () -> run ~document_starts ~query ~key ~value);
  [%expect {| (Invalid_argument "Fox.fused_grouped_attention: requires a CUDA jit") |}]
;;

let%expect_test "linearize a nonlinear head over frozen attention" =
  let features =
    Tensor.Typed.create Bfloat16 ~dims:[: 1; 1; 1; 8 :] (Bfloat16.of_float 3.)
    |> Value.of_typed_tensor
  in
  (* With one key the attention probability is exactly one. Interpret only this forward
     operation on the CPU. Any attention tangent would still be rejected. *)
  let handle op =
    let single_value =
      let open Option.Let_syntax in
      let%bind ~primitive, ~operands = Op.as_custom op in
      match Fox_nn.For_testing.grouped_attention primitive with
      | Some `Forward -> Some operands.:(2)
      | Some (`Backward _) | None -> None
    in
    Option.value_or_thunk single_value ~default:(fun () ->
      eval ~f:(fun () -> Op.eval (module Value) op))
  in
  let head x =
    let encoded =
      (Fox_nn.fused_grouped_causal_attention () [@fox])
        ~query:features
        ~key:features
        ~value:(Value.neg features)
    in
    let scale = Value.cast (Value.sum encoded) Float in
    Value.O.(scale * x * x)
  in
  let directional x =
    let _, push = linearize' ~f:head ~primals:x in
    push (Value.of_float 2.)
  in
  let x = Value.of_float 3. in
  eval_with ~handle ~f:(fun () -> directional x) |> [%sexp_of: Value.t] |> print_s;
  [%expect {| (Tensor -288 Float) |}];
  eval_with ~handle ~f:(fun () -> grad' ~f:directional ~x)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect {| (Tensor -96 Float) |}]
;;

let%expect_test "active fused attention rejects forward differentiation during tracing" =
  let shape : Shape.t = { dims = [: 1; 2; 1; 8 :]; type_ = T Bfloat16 } in
  let trace ~f =
    build_expr
      (module Value)
      (module Value)
      ~in_tree_def:(Value_tree.Def.leaf_of_shape shape)
      ~f
  in
  let directional x =
    let f key =
      (Fox_nn.fused_grouped_causal_attention () [@fox]) ~query:x ~key ~value:x
    in
    let _, push = linearize' ~primals:x ~f in
    push x
  in
  require_does_raise (fun () -> trace ~f:directional);
  [%expect
    {|
    ("Missing primitive implementation"
      (primitive (
        Fox_nn.fused_grouped_attention (
          (window        ())
          (slots_per_row ()))))
      (backend "primitive JVP"))
    |}];
  require_does_raise (fun () ->
    trace ~f:(fun x -> grad' ~x ~f:(fun y -> Value.sum (directional y))));
  [%expect
    {|
    ("Missing primitive implementation"
      (primitive (
        Fox_nn.fused_grouped_attention (
          (window        ())
          (slots_per_row ()))))
      (backend "primitive JVP"))
    |}]
;;

let%expect_test "fused attention requires explicit CUDA compilation" =
  let qkv =
    Tensor.Typed.create Bfloat16 ~dims:[: 1; 64; 3; 1; 64 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  let attention = Fox_nn.fused_causal_attention ~dropout:0. in
  require_does_raise (fun () -> eval ~f:(fun () -> (attention [@fox]) qkv));
  [%expect {| (Invalid_argument "Fox.fused_attention: requires a CUDA jit") |}];
  let run = Fox.jit attention in
  require_does_raise (fun () -> run qkv);
  [%expect {| (Invalid_argument "Fox.fused_attention: requires a CUDA jit") |}]
;;

let%expect_test "packed rotary QKV requires CUDA and matching frequency tables" =
  let qkv =
    Tensor.Typed.create Bfloat16 ~dims:[: 1; 3; 3; 2; 8 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  let layer ~time =
    let table = Fox_nn.Rotary.create ~time ~depth:8 () in
    Fox_nn.Rotary.fused_qkv ~eps:1e-6 ~query_scale:0.5 table
  in
  require_does_raise (fun () -> eval ~f:(fun () -> (layer ~time:3 [@fox]) qkv));
  [%expect {| (Invalid_argument "Fox.fused_qkv: requires a CUDA jit") |}];
  require_does_raise (fun () -> Fox.jit (layer ~time:3) qkv);
  [%expect {| (Invalid_argument "Fox.fused_qkv: requires a CUDA jit") |}];
  require_does_raise (fun () -> Fox.jit (layer ~time:2) qkv);
  [%expect
    {|
    (("Invalid primitive operands" (
       primitive (
         Fox_nn.fused_qkv (
           (eps         1E-06)
           (query_scale 0.5)))))
     ((message
       "Expected Float32 sine and cosine tables of shape [time, depth / 2]")
      (operands (
        ((dims (1 3 3 2 8)) (type_ Bfloat16))
        ((dims (2 4)) (type_ Float32))
        ((dims (2 4)) (type_ Float32))))))
    |}];
  let%fox from_table (table : Fox_nn.Rotary.t) : (Value.t[@shape [ 1; 3; 3; 2; 8 ]]) =
    (Fox_nn.Rotary.fused_qkv ~eps:1e-6 ~query_scale:0.5 table [@fox]) qkv
  in
  let table = Fox_nn.Rotary.create ~time:3 ~depth:8 () in
  require_does_raise (fun () -> Fox.jit (Fox.jvp from_table) table ~tangents:table);
  [%expect {| (Invalid_argument "Fox.fused_qkv: cannot differentiate rotary tables") |}];
  require_does_raise (fun () -> Fox.jit (Fox.vjp from_table) table ~cotangents:qkv);
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn (Invalid_argument \"Fox.fused_qkv: cannot differentiate rotary tables\"))\n (expr\n   \"a_0[3,4]: float32 a_1[3,4]: float32 ->\\\n  \\np_0 = call(a_0, a_1);\\\n  \\n( p_0 )\"))"
     (Invalid_argument "Fox.fused_qkv: cannot differentiate rotary tables"))
    |}];
  let layer = layer ~time:3 in
  let%fox tangent (x : (Value.t[@shape [ 1; 3; 3; 2; 8 ]]))
    : (Value.t[@shape [ 1; 3; 3; 2; 8 ]])
    =
    let ~value:_, ~tangent = (Fox.jvp layer [@fox]) x ~tangents:qkv in
    tangent
  in
  require_does_raise (fun () -> Fox.jit (Fox.vjp tangent) qkv ~cotangents:qkv);
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (Invalid_argument\n   \"Fox.fused_qkv: use rms_norm and Rotary.apply for higher derivatives\"))\n (expr\n   \"a_0[1,3,3,2,8]: bfloat16 ->\\\n  \\np_0 = call(a_0);\\\n  \\np_1 = call(a_0);\\\n  \\n( p_1 )\"))"
     (Invalid_argument
      "Fox.fused_qkv: use rms_norm and Rotary.apply for higher derivatives"))
    |}];
  let%fox pullback (x : (Value.t[@shape [ 1; 3; 3; 2; 8 ]]))
    : (Value.t[@shape [ 1; 3; 3; 2; 8 ]])
    =
    let ~value:_, ~cotangent = (Fox.vjp layer [@fox]) x ~cotangents:qkv in
    cotangent
  in
  require_does_raise (fun () -> Fox.jit (Fox.jvp pullback) qkv ~tangents:qkv);
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (Invalid_argument\n   \"Fox.fused_qkv: use rms_norm and Rotary.apply for higher derivatives\"))\n (expr  \"a_0[1,3,3,2,8]: bfloat16 ->\\\n       \\np_0 = call(a_0);\\\n       \\n( p_0 )\"))"
     (Invalid_argument
      "Fox.fused_qkv: use rms_norm and Rotary.apply for higher derivatives"))
    |}]
;;

let%expect_test "fused layer normalization rejects unsupported backends and types" =
  let layer = Fox_nn.fused_layer_norm () in
  let x = Tensor.Typed.create Float32 ~dims:[: 8 :] 1.s |> Value.of_typed_tensor in
  require_does_raise (fun () -> eval ~f:(fun () -> (layer [@fox]) ~weight:x x));
  [%expect {| (Invalid_argument "Fox.fused_layer_norm: requires a CUDA jit") |}];
  require_does_raise (fun () -> Fox.jit layer ~weight:x x);
  [%expect {| (Invalid_argument "Fox.fused_layer_norm: requires a CUDA jit") |}];
  let x = vector [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ] in
  require_does_raise (fun () -> Fox.jit layer ~weight:x x);
  [%expect
    {|
    (("Invalid primitive operands" (
       primitive (
         Fox_nn.normalization (
           (kind Layer)
           (eps  1E-05)))))
     ("fused_layer_norm: expected a nonempty Float32 or Bfloat16 input with 32-bit offsets and a Float32 gain matching its final axis (a multiple of 8 up to 1024)"
      (operands (
        ((dims (8)) (type_ Float))
        ((dims (8)) (type_ Float))))))
    |}]
;;

let%expect_test "fused RMSNorm requires a CUDA jit" =
  let layer = Fox_nn.fused_rms_norm () in
  let x = Tensor.Typed.create Float32 ~dims:[: 8 :] 1.s |> Value.of_typed_tensor in
  require_does_raise (fun () -> eval ~f:(fun () -> (layer [@fox]) ~weight:x x));
  [%expect {| (Invalid_argument "Fox.fused_rms_norm: requires a CUDA jit") |}];
  require_does_raise (fun () -> Fox.jit layer ~weight:x x);
  [%expect {| (Invalid_argument "Fox.fused_rms_norm: requires a CUDA jit") |}]
;;

let%expect_test "a checkpoint preserves the custom GELU derivative in a nonlinear loss" =
  let%fox loss (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let y = Value.sub ((Fox_nn.gelu_tanh [@fox]) x) (Value.of_float 1e200) in
    Value.mul y y
  in
  let show f =
    let ~value, ~tangent =
      Fox.jit
        ~result:`Host
        (Fox.jvp (Fox.grad f))
        (Value.of_float 1e200)
        ~tangents:(Value.of_float 1.)
    in
    print_s
      [%message
        "" ~d1:(Value.to_float_exn value : float) ~d2:(Value.to_float_exn tangent : float)]
  in
  show loss;
  [%expect {|
    ((d1 0)
     (d2 2))
    |}];
  show (Fox.remat loss);
  [%expect {|
    ((d1 0)
     (d2 2))
    |}]
;;
