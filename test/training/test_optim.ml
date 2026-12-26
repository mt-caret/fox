open! Core
open! Fox_core
module Optim = Fox_optim.Make (Value.Tuple2)

let pair x y = Value.of_float x, Value.of_float y

let check (expected_x, expected_y) (x, y) =
  let check expected actual =
    let actual = Value.to_float_exn actual in
    assert (Float.(abs (expected - actual) < 1e-10))
  in
  check expected_x x;
  check expected_y y
;;

let%test_unit "global clipping uses every leaf and survives large gradients" =
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Value.Tuple2)
         (module Value.Tuple2)
         ~result:`Host
         ~f:(Optim.clip_by_global_norm ~max_norm:1.)
         ())
  in
  List.iter [ 1.; 1e200 ] ~f:(fun scale ->
    let g = pair (3. *. scale) (4. *. scale) in
    check (0.6, 0.8) (run g));
  check (0., 0.) (run (pair 0. 0.));
  check (0.1, -0.2) (run (pair 0.1 (-0.2)))
;;

let%test_unit "SGD, Adam and decoupled decay" =
  let weights = pair 2. (-3.) in
  let gradients = pair 1. (-1.) in
  let state = Optim.init weights in
  let learning_rate = Value.of_float 0.1 in
  let corrections = Fox_optim.corrections ~step:1 () in
  eval ~f:(fun () ->
    check (1.9, -2.9) (Optim.sgd ~learning_rate ~gradients weights);
    let updated, (m, v) =
      Optim.adam ~learning_rate ~gradients ~corrections ~eps:1. state
    in
    check (1.95, -2.95) updated;
    check (0.1, -0.1) m;
    check (0.001, 0.001) v;
    let decayed, _ =
      Optim.adamw ~learning_rate ~gradients ~corrections ~eps:1. ~weight_decay:0.5 state
    in
    check (1.85, -2.8) decayed)
;;

let%test_unit "cosine decay reaches both endpoints and then stays constant" =
  let rate step =
    Fox_optim.cosine_decay ~steps:5 ~warmup_steps:2 ~peak:1. ~final:0. ~step
  in
  [%test_eq: float list] (List.map [ 0; 1; 2; 4; 10 ] ~f:rate) [ 0.5; 1.; 1.; 0.; 0. ];
  assert (Float.(abs (rate 3 - 0.5) < 1e-12));
  assert (Exn.does_raise (fun () -> rate (-1)));
  assert (Exn.does_raise (fun () -> Fox_optim.corrections ~step:0 ()))
;;

let%test_unit "an AdamW update below bfloat16 resolution survives in the master weights" =
  let module Optim = Fox_optim.Make (Value) in
  let initial = Value.of_tensor (Tensor.of_list Float32 [ 1.s ]) in
  let learning_rate = Value.of_float32 0.0001s in
  let corrections = Fox_optim.corrections ~type_:Float32 ~step:1 () in
  let update ((weights, _) as state) =
    let gradients =
      grad' ~x:weights ~f:(fun x ->
        let x = Value.cast x Bfloat16 in
        Value.matmul_bf16 x x)
    in
    Optim.adamw ~learning_rate ~gradients ~corrections ~weight_decay:0. state
  in
  let run =
    Staged.unstage
      (Fox_jit.jit (module Optim.State) (module Optim.State) ~result:`Host ~f:update ())
  in
  let weights, (m, v) = run (Optim.init initial) in
  List.iter [ weights; m; v ] ~f:(fun x ->
    [%test_eq: Type.Packed.t] (Value.type_ x) (T Float32));
  let weight = Tensor.Typed.get (Value.to_typed_tensor_exn Float32 weights) [: 0 :] in
  assert (Float32.(abs (weight - 0.9999s) < 1e-6s));
  [%test_eq: Float32.t] (Bfloat16.of_float32 weight |> Bfloat16.to_float32) 1.s
;;
