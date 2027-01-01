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
