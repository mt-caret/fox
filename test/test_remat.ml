open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar = Value.of_float
let as_float = Value.to_float_exn

(* Observe the actual backend result rather than the dual number seen by [f]. *)
let observe_exp ~f ~on_exp =
  Fox_effect.handle ~f ~handle:(fun op ->
    let result = Op.eval (module Value) op in
    (match op with
     | Unary (Exp, _) -> on_exp result
     | _ -> ());
    result)
;;

let block x =
  let hidden = Value.exp x in
  Value.mul hidden hidden
;;

let%expect_test "a checkpoint releases and replays a shared activation" =
  let check ~checkpoint =
    let activation = Weak.create 1 in
    let f = if checkpoint then remat ~f:block else block in
    let y, pull =
      eval ~f:(fun () ->
        observe_exp
          ~f:(fun () -> vjp' ~f ~primal:(scalar 0.))
          ~on_exp:(fun result -> Weak.set activation 0 (Some result)))
    in
    (* Probe reachability while [pull] is still live. *)
    Gc.full_major ();
    let retained = Weak.check activation 0 in
    print_s [%message (checkpoint : bool) (y : Value.t) (retained : bool)];
    List.iter [ 1.; 3. ] ~f:(fun direction ->
      let replays = ref 0 in
      let dx =
        eval ~f:(fun () ->
          observe_exp
            ~f:(fun () -> pull (scalar direction))
            ~on_exp:(fun _ -> Int.incr replays))
      in
      print_s [%message (direction : float) (dx : Value.t) ~replays:(!replays : int)])
  in
  check ~checkpoint:false;
  [%expect
    {|
    ((checkpoint false) (y (Tensor 1 Float)) (retained true))
    ((direction 1) (dx (Tensor 2 Float)) (replays 0))
    ((direction 3) (dx (Tensor 6 Float)) (replays 0))
    |}];
  check ~checkpoint:true;
  [%expect
    {|
    ((checkpoint true) (y (Tensor 1 Float)) (retained false))
    ((direction 1) (dx (Tensor 2 Float)) (replays 1))
    ((direction 3) (dx (Tensor 6 Float)) (replays 1))
    |}]
;;

let%test_unit "chained checkpoints retain block outputs and replay one block at a time" =
  let block x = Value.exp (Value.sin (Value.tanh x)) in
  let check block ~retained_per_block =
    let results = Queue.create () in
    let live () =
      Gc.full_major ();
      Queue.to_list results
      |> List.filter_map ~f:(fun (op, weak) -> Option.some_if (Weak.check weak 0) op)
    in
    let peak = ref 0 in
    let watch ~f =
      Fox_effect.handle ~f ~handle:(fun op ->
        let result = Op.eval (module Value) op in
        let weak = Weak.create 1 in
        Weak.set weak 0 (Some result);
        (* Storing the operands themselves would keep earlier results alive. *)
        Queue.enqueue results (Op.map op ~f:(fun _ -> ()), weak);
        peak := Int.max !peak (List.length (live ()));
        result)
    in
    eval ~f:(fun () ->
      let output, pull =
        watch ~f:(fun () ->
          vjp' ~f:(fun x -> block (block (block x))) ~primal:(scalar 0.5))
      in
      let expected = List.concat (List.init 3 ~f:(fun _ -> retained_per_block)) in
      [%test_eq: unit Op.t list] (live ()) expected;
      peak := 0;
      let dx = watch ~f:(fun () -> pull (scalar 1.)) in
      (* Keep the last block's public output live through the pullback. *)
      assert (Float.is_finite (as_float output));
      assert (Float.is_finite (as_float dx));
      (* Allow a block's temporary values and the remaining block inputs. Holding all
         cotangents or the replay cache across blocks exceeds this bound. *)
      if !peak > 14 then raise_s [%message "Too many live pullback results" (!peak : int)])
  in
  let exp = Op.Unary (Exp, ()) in
  let cos = Op.Unary (Cos, ()) in
  check block ~retained_per_block:[ Binary (Sub, (), ()); cos; exp ];
  check (remat ~f:block) ~retained_per_block:[ exp ];
  check (remat ~f:(fun x -> Value.cos (remat ~f:block x))) ~retained_per_block:[ cos ]
;;

let%expect_test "remat preserves forward evaluation and repeated linearization" =
  let f = remat ~f:block in
  let x = scalar 0. in
  eval ~f:(fun () ->
    let forward = f x in
    let ~value, ~tangent = jvp' ~f ~primal:x ~tangent:(scalar 2.) in
    print_s [%message (forward : Value.t) (value : Value.t) (tangent : Value.t)];
    [%expect
      {|
      ((forward (Tensor 1 Float))
       (value   (Tensor 1 Float))
       (tangent (Tensor 4 Float)))
      |}];
    let _, linear = linearize' ~f ~primals:x in
    let show direction =
      let result = linear (scalar direction) in
      print_s [%message (direction : float) (result : Value.t)]
    in
    show 1.;
    [%expect {| ((direction 1) (result (Tensor 2 Float))) |}];
    show 3.;
    [%expect {| ((direction 3) (result (Tensor 6 Float))) |}])
;;

let%expect_test "nested checkpoints preserve derivatives of captures and constants" =
  let loss (x, w) =
    remat ~f:(fun x -> Value.mul w (remat ~f:block x)) x |> Value.add (scalar 4.)
  in
  let run x = grad (module Value.Tuple2) ~f:loss ~x in
  let inputs = scalar 0., scalar 3. in
  let show ~backend (dx, dw) =
    print_s [%message (backend : string) (dx : Value.t) (dw : Value.t)]
  in
  show ~backend:"eager" (eval ~f:(fun () -> run inputs));
  let jitted =
    Fox_jit.jit (module Value.Tuple2) (module Value.Tuple2) ~result:`Host ~f:run ()
    |> Staged.unstage
  in
  show ~backend:"compiled" (jitted inputs);
  [%expect
    {|
    ((backend eager)
     (dx (Tensor 6 Float))
     (dw (Tensor 1 Float)))
    ((backend compiled)
     (dx (Tensor 6 Float))
     (dw (Tensor 1 Float)))
    |}]
;;

let%expect_test "dead checkpoints and caught exceptions do not leak replay work" =
  let f x =
    ignore (remat ~f:block x : Value.t);
    (try
       remat
         ~f:(fun x ->
           ignore (block x : Value.t);
           raise Exit)
         x
     with
     | Exit -> ());
    block x
  in
  eval ~f:(fun () ->
    let _, pull = vjp' ~f ~primal:(scalar 0.) in
    let replays = ref 0 in
    let result =
      observe_exp ~f:(fun () -> pull (scalar 1.)) ~on_exp:(fun _ -> Int.incr replays)
    in
    print_s [%message (result : Value.t) ~replays:(!replays : int)]);
  [%expect {| ((result (Tensor 2 Float)) (replays 0)) |}]
;;

let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let%expect_test "a captured matmul weight needs one backward product" =
  let weight = vector [ 3.; 4. ] in
  let f = remat ~f:(fun x -> Value.matmul x weight) in
  let products = ref 0 in
  let gradient =
    eval ~f:(fun () ->
      let _, pull = vjp' ~f ~primal:(vector [ 1.; 2. ]) in
      Fox_effect.handle
        ~f:(fun () -> pull (scalar 1.))
        ~handle:(fun op ->
          (match op with
           | Matmul _ -> Int.incr products
           | _ -> ());
          Op.eval (module Value) op))
  in
  print_s [%message (gradient : Value.t) ~products:(!products : int)];
  [%expect {| ((gradient (Tensor (3 4) (dims (2)) (type_ Float))) (products 1)) |}]
;;

let%expect_test "pullbacks skip discarded add, subtract, select and concat operands" =
  let f x =
    let zero = vector [ 0.; 0. ] in
    let k = Value.exp zero in
    let mixed = Value.sub (Value.add x k) k in
    let selected = Value.select ~mask:(Value.gt x zero) ~on_true:mixed ~on_false:k in
    Value.sum (Value.concat [ selected; k ] ~dim:0)
  in
  let gradient =
    eval ~f:(fun () ->
      let _, pull = vjp' ~f:(remat ~f) ~primal:(vector [ -1.; 2. ]) in
      observe_exp
        ~f:(fun () -> pull (scalar 1.))
        ~on_exp:(fun _ -> failwith "Replayed a discarded constant"))
  in
  print_s [%message (gradient : Value.t)];
  [%expect {| (gradient (Tensor (0 1) (dims (2)) (type_ Float))) |}]
;;

let%test_unit "a pullback releases the previous replay block when entering the next" =
  let f x = remat ~f:Value.exp x |> remat ~f:Value.exp in
  let prior = Weak.create 1 in
  let count = ref 0 in
  eval ~f:(fun () ->
    let _, pull = vjp' ~f ~primal:(scalar 0.) in
    let result =
      observe_exp
        ~f:(fun () -> pull (scalar 1.))
        ~on_exp:(fun value ->
          Int.incr count;
          Gc.full_major ();
          assert (not (Weak.check prior 0));
          Weak.set prior 0 (Some value))
    in
    [%test_eq: int] !count 2;
    [%test_eq: float] (as_float result) (Float.exp 1.))
;;

let check_gradient ~f input expected =
  let check value = assert (Tensor.allclose (Value.to_tensor_exn value) expected) in
  check (eval ~f:(fun () -> f input));
  check (Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) input)
;;

let%test_unit "a live pullback replays integer indices and Boolean masks" =
  let f x =
    let indices = Value.argmax x ~dim:1 ~keep_dims:true in
    let best = Value.take_along_axis x ~indices ~dim:1 in
    let zero = Value.broadcast (scalar 0.) ~dims:(Value.dims best) in
    Value.select ~mask:(Value.gt best zero) ~on_true:best ~on_false:zero |> Value.sum
  in
  check_gradient
    ~f:(fun x -> grad' ~f:(remat ~f) ~x)
    (Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 3. ]; [ -1.; -2. ] ]))
    (Tensor.of_list2_exn Float [ [ 0.; 1. ]; [ 0.; 0. ] ])
;;

let%test_unit "a checkpointed softmax supports second derivatives" =
  let first x = Value.slice x ~dim:0 ~start:0 ~stop:1 |> Value.sum in
  let f = remat ~f:(fun x -> first (Value.softmax ~dim:0 x)) in
  let slope x = first (grad' ~x ~f) in
  check_gradient
    ~f:(fun x -> grad' ~x ~f:slope)
    (vector [ Float.log 3.; 0. ])
    (Tensor.of_list Float [ -0.09375; 0.09375 ])
;;

let%expect_test "a checkpoint replays softmax in both first and second derivative traces" =
  let weights = vector [ 1.; 2.; 3. ] in
  let weighted_sum x = Value.sum (Value.mul weights x) in
  let f = remat ~f:(fun x -> weighted_sum (Value.exp (Value.softmax x ~dim:0))) in
  let first x = grad' ~x ~f in
  let second x = grad' ~x ~f:(fun x -> weighted_sum (first x)) in
  let softmax_count f =
    let trace = build_expr' ~in_dims:[: 3 :] ~f in
    (* Only softmax reduces a maximum here, once forward and once on replay. *)
    List.count trace.equations ~f:(fun { var = _; op } ->
      match op with
      | Max _ -> true
      | _ -> false)
  in
  print_s [%message (softmax_count first : int) (softmax_count second : int)];
  [%expect {|
    (("softmax_count first"  2)
     ("softmax_count second" 2))
    |}]
;;

let%expect_test "expressions exposed for testing contain usable checkpoint residuals" =
  let x = scalar 0. in
  let _, expr =
    eval ~f:(fun () ->
      For_testing.partially_apply_expr_flat
        [ Known x; Unknown { name = "dx"; shape = Value.shape x } ]
        ~f:(function
          | [ x; dx ] ->
            let y = remat ~f:(fun x -> Value.mul (Value.exp x) dx) x in
            [], [ y ], Value.tree_def ~dims:[::]
          | _ -> assert false))
  in
  let result = eval ~f:(fun () -> eval_expr' expr (scalar 2.)) in
  print_s [%sexp (result : Value.t)];
  [%expect {| (Tensor 2 Float) |}]
;;

let%expect_test "Fox.remat preserves labels, contracts and staged replay" =
  let%fox energy ~(x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    Value.sum (block x)
  in
  let grad = Fox.grad_and_value (Fox.remat energy) in
  let expr = Fox.Fn.trace grad ~in_tree_def:(Value.tree_def ~dims:[: 2 :]) in
  let exponentials =
    List.count expr.equations ~f:(fun eq ->
      match eq.op with
      | Unary (Exp, _) -> true
      | _ -> false)
  in
  let run = Fox.jit ~result:`Host grad in
  let ~value:y, ~gradient:dx =
    run ~x:(Value.of_tensor (Tensor.of_list Float32 [ 0.0s; 0.0s ]))
  in
  print_s [%message (exponentials : int) (y : Value.t) (dx : Value.t)];
  [%expect
    {|
    ((exponentials 2)
     (y (Tensor 2 Float32))
     (dx (Tensor (2 2) (dims (2)) (type_ Float32))))
    |}];
  require_does_raise (fun () -> run ~x:(scalar 0.));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function grad_and_value energy"
     ("Fox rank mismatch" (path x) (prefix ()) (expected ((Var n))) (actual ())))
    |}]
;;

let%expect_test "save products retains the matrix result and replays the pointwise op" =
  let%fox energy (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape []]) =
    Value.sum (Value.exp (Value.matmul x x))
  in
  let x =
    Tensor.of_list Float [ 0.; 2.; 0.; 0. ]
    |> Tensor.reshape ~dims:[: 2; 2 :]
    |> Value.of_tensor
  in
  let show f =
    let grad = Fox.grad_and_value f in
    let expr = Fox.Fn.trace grad ~in_tree_def:(Value.tree_def ~dims:(Value.dims x)) in
    let ~products, ~exponentials =
      List.fold
        expr.equations
        ~init:(~products:0, ~exponentials:0)
        ~f:(fun (~products, ~exponentials) eq ->
          match eq.op with
          | Matmul _ -> ~products:(products + 1), ~exponentials
          | Unary (Exp, _) -> ~products, ~exponentials:(exponentials + 1)
          | _ -> ~products, ~exponentials)
    in
    let ~value, ~gradient = Fox.jit ~result:`Host grad x in
    print_s
      [%message
        (products : int) (exponentials : int) (value : Value.t) (gradient : Value.t)]
  in
  show (Fox.remat energy);
  [%expect
    {|
    ((products     4)
     (exponentials 2)
     (value (Tensor 4 Float))
     (gradient (
       Tensor
       ((2 0)
        (4 2))
       (dims (2 2))
       (type_ Float))))
    |}];
  show (Fox.remat ~policy:`Save_products (Fox.remat energy));
  [%expect
    {|
    ((products     3)
     (exponentials 2)
     (value (Tensor 4 Float))
     (gradient (
       Tensor
       ((2 0)
        (4 2))
       (dims (2 2))
       (type_ Float))))
    |}]
;;

let%expect_test "Save_products retains Quartet and grouped attention across the pullback" =
  let%fox projection (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape []]) =
    let key = Value.of_i64 #42L in
    let y = Value.For_backend.quartet_linear ~key ~weight:x ~pass:Forward x in
    Value.sum (Value.mul y y)
  in
  let%fox attention (x : (Value.t[@shape [ batch; time; heads; depth ]]))
    : (Value.t[@shape []])
    =
    let kv = Value.slice x ~dim:2 ~start:0 ~stop:1 in
    (* Build the document mask inside the checkpoint. Replay would give the backward calls
       a distinct operand for segment construction and the capacity check. *)
    let scores = Value.sum x ~dims:(`Just [ 2; 3 ]) in
    let starts = Value.gt scores (Value.neg scores) in
    let y =
      Value.For_backend.fused_grouped_attention
        { inputs = { query = x; key = kv; value = kv }
        ; documents = Some { starts; slots_per_row = 2 }
        ; window = None
        ; pass = Forward
        }
    in
    Value.sum (Value.mul y y)
  in
  let show policy =
    let trace f ~dims =
      let in_tree_def = Value_tree.Def.leaf_of_shape { dims; type_ = T Bfloat16 } in
      Fox.Fn.trace (Fox.grad_and_value (Fox.remat ~policy f)) ~in_tree_def
    in
    let quartet = trace projection ~dims:[: 128; 128 :] in
    let grouped = trace attention ~dims:[: 1; 8; 2; 8 :] in
    let projections =
      List.count quartet.equations ~f:(fun eq ->
        match eq.op with
        | Quartet_linear { pass = Forward; input = _; weight = _; key = _ } -> true
        | _ -> false)
    in
    let forwards =
      List.count grouped.equations ~f:(fun eq ->
        match eq.op with
        | Fused_grouped_attention
            { pass = Forward; inputs = _; documents = _; window = _ } -> true
        | _ -> false)
    in
    let masks =
      List.count grouped.equations ~f:(fun eq ->
        match eq.op with
        | Binary (Gt, _, _) -> true
        | _ -> false)
    in
    let barriers =
      List.filter_map grouped.equations ~f:(fun eq ->
        match eq.op with
        | Fused_grouped_attention
            { pass = Backward _; inputs = _; documents = _; window = _ } ->
          Some (Map.mem grouped.replay_blocks eq.var)
        | _ -> None)
    in
    print_s
      [%message (projections : int) (forwards : int) (masks : int) (barriers : bool list)]
  in
  show `Recompute;
  [%expect
    {|
    ((projections 2)
     (forwards    2)
     (masks       2)
     (barriers (true true true)))
    |}];
  show `Save_products;
  [%expect
    {|
    ((projections 1)
     (forwards    1)
     (masks       1)
     (barriers (false false false)))
    |}]
;;

let print_replay_inputs trace =
  Expr.replay_inputs trace
  |> Map.map ~f:(fun inputs -> Set.to_list inputs |> List.map ~f:Expr.Var.name)
  |> [%sexp_of: string list Int.Map.t]
  |> print_s
;;

let%expect_test "separated runs of a replay block can depend on intervening equations" =
  let trace =
    build_expr' ~in_dims:[::] ~f:(fun x ->
      let a = Value.neg x in
      let b = Value.add x x in
      Value.mul a b)
  in
  let var i = (List.nth_exn trace.equations i).var in
  let groups = Expr.Var.Map.of_alist_exn [ var 0, 7; var 2, 7 ] in
  let trace = Expr.with_replay_blocks trace groups in
  print_replay_inputs trace;
  [%expect {| ((0 (v_0)) (1 (v_1 v_2))) |}];
  let run = Staged.unstage (Fox_jit.xla_callable trace) in
  let result = Nonempty_list.hd (run [ Tensor.of_float 3. ] []) in
  print_s [%message (result : Tensor.t)];
  let again = build_expr' ~in_dims:[::] ~f:(eval_expr' trace) in
  [%test_eq: unit Expr.t] (Expr.map trace ~f:ignore) (Expr.map again ~f:ignore);
  [%expect {| (result -18) |}]
;;

let%expect_test "each invocation of a saved pullback keeps its own replay dependency" =
  let%fox twice (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let _, pull = vjp' ~f:(remat ~f:Value.exp) ~primal:x in
    let first = pull (Value.sin x) in
    let second = pull (Value.neg x) in
    Value.add first second
  in
  let trace = Fox.Fn.trace twice ~in_tree_def:(Value.tree_def ~dims:[::]) in
  print_replay_inputs trace;
  [%expect {|
    ((0 (v_0 v_2))
     (1 (v_0 v_5)))
    |}];
  let again = build_expr' ~in_dims:[::] ~f:(eval_expr' trace) in
  [%test_eq: unit Expr.t] (Expr.map trace ~f:ignore) (Expr.map again ~f:ignore)
;;

let%expect_test "a block waits for the cotangents of all its outputs" =
  let show ~block ~loss =
    let f x =
      let ~next, ~auxiliary = remat ~f:block x in
      loss ~next ~auxiliary
    in
    print_replay_inputs (build_expr' ~in_dims:[: 2 :] ~f:(fun x -> grad' ~f ~x))
  in
  let activations x =
    let a = Value.tanh x in
    ~next:(Value.sin a), ~auxiliary:(Value.mean (Value.mul a a))
  in
  (* The reverse pass reads the activations for the auxiliary output first, and its
     cotangent is a constant. *)
  show ~block:activations ~loss:(fun ~next ~auxiliary ->
    Value.add (Value.sum (Value.exp next)) auxiliary);
  [%expect {| ((0 (c_0 c_1 c_5 v_0 v_26))) |}];
  show ~block:activations ~loss:(fun ~next ~auxiliary ->
    Value.add (Value.sum (Value.exp next)) (Value.exp auxiliary));
  [%expect {| ((0 (c_0 c_1 v_0 v_27 v_28))) |}];
  (* The cotangent of a linear or unchanged state reaches the input without a replay. *)
  show
    ~block:(fun x -> ~next:(Value.scale x 2.), ~auxiliary:(Value.sum (Value.sin x)))
    ~loss:(fun ~next ~auxiliary -> Value.add (Value.sum (Value.exp next)) auxiliary);
  [%expect {| ((0 (c_0 c_2 v_0 v_13))) |}];
  show
    ~block:(fun x -> ~next:x, ~auxiliary:(Value.sum (Value.sin x)))
    ~loss:(fun ~next ~auxiliary -> Value.add (Value.sum (Value.exp next)) auxiliary);
  [%expect {| ((0 (c_0 v_0 v_9))) |}]
;;

let%expect_test "in a chain of checkpoints, each block waits for the one after it" =
  let block = remat ~f:(fun x -> Value.exp (Value.sin x)) in
  let trace =
    build_expr' ~in_dims:[::] ~f:(fun x -> grad' ~f:(fun x -> block (block x)) ~x)
  in
  print_endline (Expr.to_string_hum trace ~value_to_string:Value.to_string);
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 1 Float)
    v_1[]: float = sin v_0;
    v_2[]: float = cos v_0;
    v_3[]: float = exp v_1;
    v_4[]: float = sin v_3;
    v_5[]: float = cos v_3;
    v_6[]: float = exp v_4;
    v_7[]: float = sin v_3;
    v_8[]: float = exp v_7;
    v_9[]: float = mul v_8 c_0;
    v_10[]: float = cos v_3;
    v_11[]: float = mul v_10 v_9;
    v_12[]: float = sin v_0;
    v_13[]: float = exp v_12;
    v_14[]: float = mul v_13 v_11;
    v_15[]: float = cos v_0;
    v_16[]: float = mul v_15 v_14;
    ( v_16 )
    |}];
  print_replay_inputs trace;
  [%expect {|
    ((0 (c_0 v_3))
     (1 (v_0 v_11)))
    |}]
;;

let%expect_test "the transpose and replay share one barrier even after unrelated work" =
  let%fox pullback
    ~(x : (Value.t[@shape []]))
    ~(scale : (Value.t[@shape []]))
    ~(seed : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    let f x = Value.mul scale (Value.exp x) in
    let _, pull = vjp' ~f:(remat ~f) ~primal:x in
    let cotangent = Value.neg seed in
    ignore (Value.sin x : Value.t);
    pull cotangent
  in
  let run = Fox.jit ~result:`Host ~retrace:true ~print_hlo:true pullback in
  let call seed =
    let dx = run ~x:(scalar 0.) ~scale:(scalar 2.) ~seed:(scalar seed) in
    let hlo = [%expect.output] in
    print_s [%message (seed : float) (dx : Value.t)];
    hlo
  in
  let hlo = call 3. in
  (* The transpose multiplies the cotangent by [scale]. It must use the same barrier as
     the operation that recomputes [exp x]. *)
  String.split_lines hlo
  |> List.filter ~f:(fun line ->
    List.exists [ " tuple("; " opt-barrier("; "get-tuple-element" ] ~f:(fun substring ->
      String.is_substring line ~substring))
  |> List.iter ~f:print_endline;
  [%expect
    {|
    ((seed 3) (dx (Tensor -6 Float)))
      tuple.2 = (f64[], f64[], f64[]) tuple(v_0.1, v_1.1, negate.1)
      opt-barrier.1 = (f64[], f64[], f64[]) opt-barrier(tuple.2)
      get-tuple-element.3 = f64[] get-tuple-element(opt-barrier.1), index=0
      exponential.3 = f64[] exponential(get-tuple-element.3)
      get-tuple-element.4 = f64[] get-tuple-element(opt-barrier.1), index=1
      get-tuple-element.5 = f64[] get-tuple-element(opt-barrier.1), index=2
      multiply.6 = f64[] multiply(get-tuple-element.4, get-tuple-element.5)
      ROOT tuple.3 = (f64[]) tuple(multiply.7)
    |}];
  (* The second call reuses the compiled program. *)
  print_string (call 5.);
  [%expect {| ((seed 5) (dx (Tensor -10 Float))) |}]
;;

let%expect_test "barriers protect replay inputs and allow executable reuse" =
  let twice x =
    let y = block x in
    Value.mul y y
  in
  let show ?(retrace = true) f =
    let run =
      Fox_jit.jit
        (module Value)
        (module Value.With_gradient)
        ~f:(fun x -> grad_and_value' ~f ~x)
        ~retrace
        ~print_hlo:true
        ~result:`Host
        ()
      |> Staged.unstage
    in
    let call () =
      let ~value:y, ~gradient:dx = run (scalar 0.) in
      ~value:(as_float y), ~gradient:(as_float dx), ~hlo:[%expect.output]
    in
    let ~value, ~gradient, ~hlo = call () in
    let compilations =
      String.split_lines hlo |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    let barriers =
      String.split_lines hlo
      |> List.count ~f:(String.is_substring ~substring:" opt-barrier(")
    in
    let ~hlo:cached, .. = call () in
    let round = Float.round_significant ~significant_digits:6 in
    let value = round value in
    let gradient = round gradient in
    print_s
      [%message (compilations : int) (barriers : int) (value : float) (gradient : float)];
    print_string cached
  in
  show twice;
  [%expect
    {|
    ((compilations 1)
     (barriers     0)
     (value        1)
     (gradient     4))
    |}];
  let bias = scalar 0. in
  let shifted x = twice (Value.add (Value.add x bias) bias) in
  show ~retrace:false (remat ~f:shifted);
  [%expect
    {|
    ((compilations 1)
     (barriers     1)
     (value        1)
     (gradient     4))
    |}];
  show (remat ~f:twice);
  [%expect
    {|
    ((compilations 1)
     (barriers     1)
     (value        1)
     (gradient     4))
    |}];
  show (fun x -> Value.add (remat ~f:twice x) (remat ~f:twice x));
  [%expect
    {|
    ((compilations 1)
     (barriers     2)
     (value        2)
     (gradient     8))
    |}];
  show (fun x -> remat ~f:block (remat ~f:block x));
  [%expect
    {|
    ((compilations 1)
     (barriers     2)
     (value        7.38906)
     (gradient     29.5562))
    |}];
  show (remat ~f:(fun x -> Value.exp (Value.mul x (Value.sin x))));
  [%expect
    {|
    ((compilations 1)
     (barriers     1)
     (value        1)
     (gradient     0))
    |}]
;;

let%expect_test "every equation emitted by a replayed operation joins its block" =
  let first x = grad' ~x ~f:(remat ~f:block) in
  let trace = build_expr' ~in_dims:[::] ~f:(fun x -> derivative ~x ~f:first) in
  List.iter trace.equations ~f:(fun { var; op } ->
    match Map.find trace.replay_blocks var with
    | None -> ()
    | Some block ->
      let op = Op.to_string op ~f:(Fn.const "_") in
      print_s [%message (block : int) (op : string)]);
  [%expect
    {|
    ((block 0)
     (op    "exp _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "add _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "add _ _"))
    ((block 0)
     (op    "add _ _"))
    ((block 0)
     (op    "add _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "mul _ _"))
    ((block 0)
     (op    "add _ _"))
    |}]
;;

let%expect_test "re-staging preserves replay boundaries under higher-order \
                 differentiation"
  =
  let first x = grad' ~x ~f:(remat ~f:block) in
  let second x = derivative ~x ~f:first in
  let trace = build_expr' ~in_dims:[::] ~f:second in
  print_replay_inputs trace;
  [%expect {| ((0 (c_0 c_1 c_2 c_3 v_0))) |}];
  let again = build_expr' ~in_dims:[::] ~f:(eval_expr' trace) in
  [%test_eq: unit Expr.t] (Expr.map trace ~f:ignore) (Expr.map again ~f:ignore);
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f:(eval_expr' trace) ()) in
  print_s [%sexp (run (scalar 0.) : Value.t)];
  [%expect {| (Tensor 4 Float) |}]
;;
