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
