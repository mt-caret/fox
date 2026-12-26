open! Core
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

let%test_unit "a checkpoint releases and replays a shared activation" =
  let check ~checkpoint =
    let activation = Weak.create 1 in
    let f = if checkpoint then remat ~f:block else block in
    let y, pull =
      eval ~f:(fun () ->
        observe_exp
          ~f:(fun () -> vjp' ~f ~primal:(scalar 0.))
          ~on_exp:(fun result -> Weak.set activation 0 (Some result)))
    in
    [%test_eq: float] (as_float y) 1.;
    (* Probe reachability while [pull] is still live. *)
    Gc.full_major ();
    [%test_eq: bool] (Weak.check activation 0) (not checkpoint);
    List.iter [ 1.; 3. ] ~f:(fun direction ->
      let replays = ref 0 in
      let dx =
        eval ~f:(fun () ->
          observe_exp
            ~f:(fun () -> pull (scalar direction))
            ~on_exp:(fun _ -> Int.incr replays))
      in
      [%test_eq: float] (as_float dx) (2. *. direction);
      [%test_eq: int] !replays (Bool.to_int checkpoint))
  in
  check ~checkpoint:false;
  check ~checkpoint:true
;;

let%test_unit "remat preserves forward evaluation and repeated linearization" =
  let f = remat ~f:block in
  let x = scalar 0. in
  eval ~f:(fun () ->
    [%test_eq: float] (as_float (f x)) 1.;
    let y, dy = jvp' ~f ~primal:x ~tangent:(scalar 2.) in
    [%test_eq: float] (as_float y) 1.;
    [%test_eq: float] (as_float dy) 4.;
    let _, linear = linearize' ~f ~primals:x in
    [%test_eq: float] (as_float (linear (scalar 1.))) 2.;
    [%test_eq: float] (as_float (linear (scalar 3.))) 6.)
;;

let%test_unit "nested checkpoints preserve derivatives of captures and constants" =
  let loss (x, w) =
    remat ~f:(fun x -> Value.mul w (remat ~f:block x)) x |> Value.add (scalar 4.)
  in
  let run x = grad (module Value.Tuple2) ~f:loss ~x in
  let inputs = scalar 0., scalar 3. in
  let check (dx, dw) =
    [%test_eq: float] (as_float dx) 6.;
    [%test_eq: float] (as_float dw) 1.
  in
  check (eval ~f:(fun () -> run inputs));
  let jitted =
    Fox_jit.jit (module Value.Tuple2) (module Value.Tuple2) ~result:`Host ~f:run ()
    |> Staged.unstage
  in
  check (jitted inputs)
;;

let%test_unit "dead checkpoints and caught exceptions do not leak replay work" =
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
    let result =
      observe_exp ~f:(fun () -> pull (scalar 1.)) ~on_exp:(fun _ -> assert false)
    in
    [%test_eq: float] (as_float result) 2.)
;;

let%test_unit "Fox.remat preserves labels, contracts and staged replay" =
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
  [%test_eq: int] exponentials 2;
  let run = Fox.jit ~result:`Host grad in
  let y, dx = run ~x:(Value.of_tensor (Tensor.of_list Float32 [ 0.0s; 0.0s ])) in
  [%test_eq: float] (as_float y) 2.;
  assert (Tensor.allclose (Value.to_tensor_exn dx) (Tensor.of_list Float32 [ 2.0s; 2.0s ]));
  assert (Exn.does_raise (fun () -> run ~x:(scalar 0.)))
;;

let%expect_test "barriers protect replay inputs and allow executable reuse" =
  let twice x =
    let y = block x in
    Value.mul y y
  in
  let check f ~value ~barriers =
    let run =
      Fox_jit.jit
        (module Value)
        (module Value.Tuple2)
        ~f:(fun x -> grad_and_value' ~f ~x)
        ~retrace:true
        ~print_hlo:true
        ~result:`Host
        ()
      |> Staged.unstage
    in
    let call () =
      let y, dx = run (scalar 0.) in
      [%test_eq: float] (as_float y) value;
      [%test_eq: float] (as_float dx) (4. *. value);
      [%expect.output]
    in
    let hlo = call () in
    assert (String.is_substring hlo ~substring:"HloModule");
    let count =
      String.split_lines hlo
      |> List.count ~f:(String.is_substring ~substring:" opt-barrier(")
    in
    [%test_eq: int] count barriers;
    [%test_eq: string] (call ()) ""
  in
  check twice ~value:1. ~barriers:0;
  check (remat ~f:twice) ~value:1. ~barriers:1;
  check (fun x -> Value.add (remat ~f:twice x) (remat ~f:twice x)) ~value:2. ~barriers:2
;;

let%test_unit "re-staging preserves replay boundaries under higher-order differentiation" =
  let first x = grad' ~x ~f:(remat ~f:block) in
  let second x = derivative ~x ~f:first in
  let trace = build_expr' ~in_dims:[::] ~f:second in
  assert (not (Map.is_empty trace.replay_blocks));
  let again = build_expr' ~in_dims:[::] ~f:(eval_expr' trace) in
  [%test_eq: unit Expr.t] (Expr.map trace ~f:ignore) (Expr.map again ~f:ignore);
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f:(eval_expr' trace) ()) in
  [%test_eq: float] (as_float (run (scalar 0.))) 4.
;;
