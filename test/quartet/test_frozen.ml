open! Core
open! Ox
open! Fox_core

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
  [%expect {| ((value (Tensor -9 Float)) (cotangent (Tensor -12 Float))) |}];
  let%fox directional (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let _, push = linearize' ~f:(head [@fox]) ~primals:x in
    push (Value.of_float 2.)
  in
  let tangent = Fox.jit ~result:`Host directional x in
  print_s [%sexp (tangent : Value.t)];
  [%expect {| (Tensor -12 Float) |}]
;;

let%expect_test "a single active operand keeps its Quartet pullback" =
  let%fox loss
    ~(wrt : ([ `Input | `Weight ][@static]))
    (x : (Value.t[@shape [ 128; 128 ]]))
    : (Value.t[@shape []])
    =
    let linear = (Fox_quartet.linear [@fox]) ~key in
    let features =
      match wrt with
      | `Input -> linear ~weight:impulse x
      | `Weight -> linear ~weight:x impulse
    in
    Value.sum (Value.mul features impulse)
  in
  let show wrt =
    let gradient = Fox.jit ~result:`Host (Fox.grad (loss ~wrt)) impulse in
    let value = Tensor.get_exn Bfloat16 (Value.to_tensor_exn gradient) [: 0; 0 :] in
    print_s [%sexp (Bfloat16.to_float value : float)]
  in
  show `Input;
  [%expect {| 0.99609375 |}];
  show `Weight;
  [%expect {| 0.99609375 |}]
;;
