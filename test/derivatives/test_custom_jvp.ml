open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let show x = print_s [%sexp (Value.to_float_exn x : float)]
let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x

let%fox push
  ~(input : (Value.t[@shape []]))
  ~(primal : (Value.t[@shape []]))
  ~(tangent : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  Value.O.((input + primal) * tangent)
;;

let custom = Fox.custom_jvp square ~tangent:push

let%expect_test "a custom pushforward is also transposed by grad" =
  let run () =
    let ~value, ~tangent = (Fox.jvp custom [@fox]) (scalar 3.) ~tangents:(scalar 2.) in
    show value;
    show tangent;
    show ((Fox.grad custom [@fox]) (scalar 3.))
  in
  eval ~f:run;
  [%expect {|
    9
    24
    12
    |}];
  show (Fox.jit ~result:`Host (Fox.grad custom) (scalar 3.));
  [%expect {| 12 |}]
;;

let%expect_test "outer derivatives use the rule again when differentiating the primal" =
  (* d(x + custom(x)) = 1 + (x + x²), including when rematerialized. *)
  let twice f = Fox.grad (Fox.grad f) in
  let run f = show (Fox.jit ~result:`Host (twice f) (scalar 3.)) in
  run custom;
  [%expect {| 13 |}];
  run (Fox.remat custom);
  [%expect {| 13 |}];
  eval ~f:(fun () ->
    let gradient = Fox.grad (Fox.remat custom) [@fox] in
    let ~value, ~tangent = jvp' ~f:gradient ~primal:(scalar 3.) ~tangent:(scalar 2.) in
    show value;
    show tangent);
  [%expect {|
    12
    26
    |}]
;;

let%expect_test "two labelled inputs and two outputs retain the original signature" =
  let%fox pair ~(x : (Value.t[@shape []])) ~(y : (Value.t[@shape []]))
    : left:(Value.t[@shape []]) * right:(Value.t[@shape []])
    =
    ~left:(Value.add x y), ~right:(Value.mul x y)
  in
  let%fox swap
    ~(input : x:(Value.t[@shape []]) * y:(Value.t[@shape []]))
    ~(primal : left:(Value.t[@shape []]) * right:(Value.t[@shape []]))
    ~(tangent : x:(Value.t[@shape []]) * y:(Value.t[@shape []]))
    : left:(Value.t[@shape []]) * right:(Value.t[@shape []])
    =
    let _ = input, primal in
    let ~x, ~y = tangent in
    ~left:y, ~right:x
  in
  let f = Fox.custom_jvp pair ~tangent:swap in
  let ~value:(~left, ~right), ~cotangent:(~x, ~y) =
    Fox.jit
      ~result:`Host
      (Fox.vjp f)
      ~x:(scalar 3.)
      ~y:(scalar 5.)
      ~cotangents:(~left:(scalar 11.), ~right:(scalar 13.))
  in
  show left;
  show right;
  show x;
  show y;
  [%expect {|
    8
    15
    13
    11
    |}]
;;

let make ~f =
  let%fox rule
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : Value.t
    =
    let _ = input in
    f ~primal ~tangent
  in
  Fox.custom_jvp square ~tangent:rule
;;

let%expect_test "reject nonlinear, affine and tangent-dependent control" =
  let check f =
    require_does_raise (fun () ->
      eval ~f:(fun () -> (Fox.grad (make ~f) [@fox]) (scalar 3.)))
  in
  check (fun ~primal:_ ~tangent -> Value.mul tangent tangent);
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: the tangent rule must be linear in its tangent argument")
    |}];
  check (fun ~primal ~tangent -> Value.add primal tangent);
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: the tangent rule must be linear in its tangent argument")
    |}];
  check (fun ~primal ~tangent ->
    Value.select ~mask:(Value.gt tangent primal) ~on_true:tangent ~on_false:(scalar 0.));
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: the tangent rule must be linear in its tangent argument")
    |}];
  check (fun ~primal ~tangent:_ -> primal);
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: the tangent rule must be linear in its tangent argument")
    |}];
  check (fun ~primal:_ ~tangent -> Value.broadcast tangent ~dims:[: 2 :]);
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: tangent must match the output tree, shapes and types")
    |}];
  check (fun ~primal:_ ~tangent -> Value.cast tangent Float32);
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: tangent must match the output tree, shapes and types")
    |}]
;;

let%expect_test "primal selection with a zero branch is homogeneous" =
  let conditional =
    make ~f:(fun ~primal ~tangent ->
      Value.select
        ~mask:(Value.gt primal (scalar 1.))
        ~on_true:tangent
        ~on_false:(scalar 0.))
  in
  let run = Fox.jit ~result:`Host (Fox.grad conditional) in
  show (run (scalar 0.5));
  [%expect {| 0 |}];
  show (run (scalar 2.));
  [%expect {| 1 |}]
;;

let%expect_test "reject a traced closure in both the primal and its rule" =
  let%fox hidden (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox primal (y : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.add x y in
    (Fox.custom_jvp primal ~tangent:push [@fox]) x
  in
  require_does_raise (fun () -> Fox.jit hidden (scalar 1.));
  [%expect
    {|
    (Invalid_argument
     "Fox: pass traced values explicitly to a custom derivative rule")
    |}];
  let%fox captures (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    (make ~f:(fun ~primal:_ ~tangent -> Value.mul x tangent) [@fox]) x
  in
  require_does_raise (fun () ->
    eval ~f:(fun () -> (Fox.grad captures [@fox]) (scalar 1.)));
  [%expect
    {|
    (Invalid_argument
     "Fox: pass traced values explicitly to a custom derivative rule")
    |}]
;;

let%expect_test "retracing refreshes static coefficients and tangent rules together" =
  let rate = ref 2. in
  let%fox scaled (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.scale x !rate
  in
  let%fox direction
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    let _ = input, primal in
    Value.scale tangent (!rate +. 1.)
  in
  let run =
    Fox.jit
      ~result:`Host
      ~retrace:true
      (Fox.grad_and_value (Fox.custom_jvp scaled ~tangent:direction))
  in
  let step () =
    let ~value, ~gradient = run (scalar 10.) in
    show value;
    show gradient
  in
  step ();
  [%expect {|
    20
    3
    |}];
  rate := 3.;
  step ();
  [%expect {|
    30
    4
    |}]
;;

let%expect_test "a call independent of this derivative skips the tangent rule" =
  let f = make ~f:(fun ~primal ~tangent -> Value.div tangent primal) in
  let%fox add_zero (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.add x ((f [@fox]) (scalar 0.))
  in
  let ~value, ~tangent =
    eval ~f:(fun () -> (Fox.jvp add_zero [@fox]) (scalar 3.) ~tangents:(scalar 2.))
  in
  show value;
  show tangent;
  [%expect {|
    3
    2
    |}]
;;

let%expect_test "widening a matrix product also widens both transposed products" =
  let%fox product ~(x : (Value.t[@shape [ 1; 1 ]])) ~(y : (Value.t[@shape [ 1; 1 ]]))
    : (Value.t[@shape [ 1; 1 ]])
    =
    Value.matmul ~out_type:(T Float32) x y
  in
  let%fox tangent
    ~(input : x:(Value.t[@shape [ 1; 1 ]]) * y:(Value.t[@shape [ 1; 1 ]]))
    ~(primal : (Value.t[@shape [ 1; 1 ]]))
    ~(tangent : x:(Value.t[@shape [ 1; 1 ]]) * y:(Value.t[@shape [ 1; 1 ]]))
    : (Value.t[@shape [ 1; 1 ]])
    =
    let _ = primal in
    let ~x, ~y = input in
    let ~x:dx, ~y:dy = tangent in
    Value.add ((product [@fox]) ~x:dx ~y) ((product [@fox]) ~x ~y:dy)
  in
  let f = Fox.custom_jvp product ~tangent in
  let matrix type_ x =
    Tensor.of_float ~type_ x |> Tensor.reshape ~dims:[: 1; 1 :] |> Value.of_tensor
  in
  let x = matrix Bfloat16 3. in
  let y = matrix Bfloat16 5. in
  let show v =
    print_s [%sexp (Value.type_ v : Type.Packed.t), (Value.to_tensor_exn v : Tensor.t)]
  in
  let ~value, ~tangent =
    eval ~f:(fun () -> (Fox.jvp f [@fox]) ~x ~y ~tangents:(~x, ~y))
  in
  show value;
  show tangent;
  [%expect {|
    (Float32 ((15)))
    (Float32 ((30)))
    |}];
  (* The seed rounds to one in Bfloat16. Both products must use it before rounding. *)
  let ~value:_, ~cotangent:(~x, ~y) =
    Fox.jit ~result:`Host (Fox.vjp f) ~x ~y ~cotangents:(matrix Float32 1.00390625)
  in
  show x;
  show y;
  [%expect {|
    (Bfloat16 ((5.03125)))
    (Bfloat16 ((3.015625)))
    |}]
;;

let%expect_test "a projection with a constant array can run without an Op handler" =
  let%fox first ~(x : (Value.t[@shape []])) ~(other : (Value.t[@shape [ n ]]))
    : (Value.t[@shape []])
    =
    let _ = other in
    x
  in
  let%fox project
    ~(input : x:(Value.t[@shape []]) * other:(Value.t[@shape [ n ]]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : x:(Value.t[@shape []]) * other:(Value.t[@shape [ n ]]))
    : (Value.t[@shape []])
    =
    let _ = input, primal in
    let ~x, ~other:_ = tangent in
    x
  in
  let f = Fox.custom_jvp first ~tangent:project in
  let run other =
    let ~value, ~tangent =
      jvp' ~primal:(scalar 3.) ~tangent:(scalar 7.) ~f:(fun x -> (f [@fox]) ~x ~other)
    in
    print_s [%message (value : Value.t) (tangent : Value.t)]
  in
  run (Value.of_tensor (Tensor.indices [: 1; 2 :]));
  [%expect {|
    ((value   (Tensor 3 Float))
     (tangent (Tensor 7 Float)))
    |}];
  run (Value.of_tensor (Tensor.of_list Float [ 4.; 5. ]));
  [%expect {|
    ((value   (Tensor 3 Float))
     (tangent (Tensor 7 Float)))
    |}]
;;

let%expect_test "runtime masks and indices remain coefficients in both directions" =
  let%fox pick
    ~(x : (Value.t[@shape []]))
    ~(mask : (Value.t[@shape []]))
    ~(ids : (Value.t[@shape [ 1 ]]))
    : (Value.t[@shape []])
    =
    let choices = Value.of_tensor (Tensor.of_list Float [ 3.; 5. ]) in
    let rate = Value.gather choices ~dim:0 ~indices:ids |> Value.reshape ~dims:[::] in
    Value.select ~mask ~on_true:(Value.mul x rate) ~on_false:(scalar 0.)
  in
  let%fox tangent
    ~(input :
        x:(Value.t[@shape []]) * mask:(Value.t[@shape []]) * ids:(Value.t[@shape [ 1 ]]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent :
        x:(Value.t[@shape []]) * mask:(Value.t[@shape []]) * ids:(Value.t[@shape [ 1 ]]))
    : (Value.t[@shape []])
    =
    let _ = primal in
    let ~x:_, ~mask, ~ids = input in
    let ~x, ~mask:_, ~ids:_ = tangent in
    (pick [@fox]) ~x ~mask ~ids
  in
  let f = Fox.custom_jvp pick ~tangent in
  let%fox both (x : (Value.t[@shape []])) ~(ids : (Value.t[@shape [ 1 ]]))
    : tangent:(Value.t[@shape []]) * gradient:(Value.t[@shape []])
    =
    let%fox apply (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
      (f [@fox]) ~x ~mask:(Value.gt x (scalar 0.)) ~ids
    in
    let ~value:_, ~tangent = (Fox.jvp apply [@fox]) x ~tangents:(scalar 2.) in
    ~tangent, ~gradient:((Fox.grad apply [@fox]) x)
  in
  let run = Fox.jit ~result:`Host both in
  let test x ~id =
    let ~tangent, ~gradient = run (scalar x) ~ids:(Value.indices [: id :]) in
    show tangent;
    show gradient
  in
  test 1. ~id:1;
  [%expect {|
    10
    5
    |}];
  test 1. ~id:0;
  [%expect {|
    6
    3
    |}];
  test (-1.) ~id:0;
  [%expect {|
    0
    0
    |}]
;;

let%expect_test "products of two zero constants are homogeneous" =
  let check f =
    let rule = make ~f:(fun ~primal:_ ~tangent -> Value.add tangent (f (scalar 0.))) in
    show (eval ~f:(fun () -> (Fox.grad rule [@fox]) (scalar 2.)))
  in
  check (fun x -> Value.mul x x);
  [%expect {| 1 |}];
  check (fun x ->
    let matrix = Value.reshape x ~dims:[: 1; 1 :] in
    Value.matmul matrix matrix |> Value.reshape ~dims:[::]);
  [%expect {| 1 |}]
;;
