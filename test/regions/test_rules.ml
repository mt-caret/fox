open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let show value = print_s [%sexp (Value.to_float_exn value : float)]

(* With inputs 2 and 3 the primal is 6x^3 + 3x^2 + x. *)
let%fox loop (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    ~carry:Value.O.((carry * x * input) + x), ~output:()
  in
  let ~carry, ~outputs:() = Fox.Control.scan step ~init:x (vector [ 2.; 3. ]) in
  carry
;;

let%fox push
  ~(input : (Value.t[@shape []]))
  ~(primal : (Value.t[@shape []]))
  ~(tangent : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  Value.O.((input + primal) * tangent)
;;

let%expect_test "a custom JVP can call a scan in its primal" =
  let f = Fox.custom_jvp loop ~tangent:push in
  let ~value, ~tangent =
    Fox.jit ~result:`Host (Fox.jvp f) (scalar 2.) ~tangents:(scalar 3.)
  in
  show value;
  show tangent;
  [%expect {|
   62
   192
   |}]
;;

let%expect_test "a tangent rule cannot pass the tangent through a scan" =
  let%fox tangent
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.O.((input + primal) * (loop [@fox]) tangent)
  in
  let f = Fox.custom_jvp loop ~tangent in
  require_does_raise (fun () ->
    eval ~f:(fun () -> (Fox.jvp f [@fox]) (scalar 2.) ~tangents:(scalar 1.)));
  [%expect
    {|
   (Invalid_argument
    "Fox.custom_jvp: control flow may only compute tangent-independent coefficients")
   |}]
;;

let%expect_test "even a discarded scan result cannot capture a tangent" =
  let%fox tangent
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let _ = Value.mul carry tangent in
      ~carry:(Value.add carry input), ~output:()
    in
    let ~carry, ~outputs:() = Fox.Control.scan step ~init:input (vector [ 2. ]) in
    Value.O.((carry + primal) * tangent)
  in
  let f = Fox.custom_jvp loop ~tangent in
  require_does_raise (fun () ->
    eval ~f:(fun () ->
      let _, push = linearize' ~f:(f [@fox]) ~primals:(scalar 2.) in
      push (scalar 1.)));
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: control flow may only compute tangent-independent coefficients")
    |}];
  require_does_raise (fun () -> Fox.jit (Fox.grad f) (scalar 2.));
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: control flow may only compute tangent-independent coefficients")
    |}]
;;

let check f =
  let x = scalar 3. in
  let df = Fox.grad f in
  let ~value:first, ~tangent:forward =
    Fox.jit ~result:`Host (Fox.jvp df) x ~tangents:(scalar 1.)
  in
  let reverse = Fox.jit ~result:`Host (Fox.grad df) x in
  let to_float = Value.to_float_exn in
  print_s
    [%message
      ""
        ~gradient:(to_float first : float)
        ~forward_over_reverse:(to_float forward : float)
        ~reverse_over_reverse:(to_float reverse : float)]
;;

let%expect_test "transposing the tangent of a scanned primal" =
  let f = Fox.custom_jvp loop ~tangent:push in
  show (Fox.jit ~result:`Host (Fox.grad f) (scalar 2.));
  [%expect {| 64 |}];
  show (Fox.jit ~result:`Host (Fox.grad (Fox.grad f)) (scalar 2.));
  [%expect {| 65 |}]
;;

let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x
let special = Fox.custom_jvp square ~tangent:push

let%expect_test "an authored derivative in the pullback of a checkpointed step" =
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:(Value.mul x x), ~residuals:x
  in
  let%fox backward
    ~(residuals : (Value.t[@shape []]))
    ~(cotangents : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.mul ((special [@fox]) residuals) cotangents
  in
  let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward ~backward in
  let%fox run (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      ~carry:(Value.add ((f [@fox]) carry) input), ~output:()
    in
    let ~carry, ~outputs:() = Fox.Control.scan (Fox.remat step) ~init:x (vector [ 0. ]) in
    carry
  in
  (* The first derivative is the primal x². Its authored derivative at x=3 is 3+9. *)
  check run;
  [%expect
    {|
   ((gradient             9)
    (forward_over_reverse 12)
    (reverse_over_reverse 12))
   |}]
;;

let%fox negate (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.neg x

let%fox branch (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  Fox.Control.cond ~predicate:(Value.gt x (scalar 0.)) ~on_true:special ~on_false:negate x
;;

let%expect_test "a branch preserves the rule used to differentiate a saved primal" =
  (* Applying the ordinary square rule to the saved result would give 1 + 2x = 7. *)
  check special;
  [%expect
    {|
   ((gradient             12)
    (forward_over_reverse 13)
    (reverse_over_reverse 13))
   |}];
  check branch;
  [%expect
    {|
   ((gradient             12)
    (forward_over_reverse 13)
    (reverse_over_reverse 13))
   |}];
  let inner = Fox.custom_jvp branch ~tangent:push in
  check (Fox.custom_jvp inner ~tangent:push);
  [%expect
    {|
   ((gradient             12)
    (forward_over_reverse 13)
    (reverse_over_reverse 13))
   |}]
;;

let%expect_test "a custom VJP can choose a residual and scan in its pullback" =
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:((loop [@fox]) x), ~residuals:((branch [@fox]) x)
  in
  let%fox backward
    ~(residuals : (Value.t[@shape []]))
    ~(cotangents : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.mul ((loop [@fox]) residuals) cotangents
  in
  let f = Fox.custom_vjp loop ~residuals:Fox.Spec.scalar ~forward ~backward in
  show (Fox.jit ~result:`Host (Fox.grad f) (scalar 2.));
  [%expect {| 436 |}];
  show (Fox.jit ~result:`Host (Fox.grad (Fox.grad f)) (scalar 2.));
  [%expect {| 1878 |}]
;;

let%expect_test "a custom JVP coefficient can itself use control flow" =
  let%fox tangent
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.O.(((branch [@fox]) input + (loop [@fox]) primal) * tangent)
  in
  let f = Fox.custom_jvp square ~tangent in
  show (Fox.jit ~result:`Host (Fox.grad f) (scalar 2.));
  [%expect {| 440 |}];
  show (Fox.jit ~result:`Host (Fox.grad (Fox.grad f)) (scalar 2.));
  [%expect {| 137726 |}]
;;
