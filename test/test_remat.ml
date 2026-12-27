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
