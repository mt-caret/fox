open! Core
open! Ox
open! Expect_test_helpers_core
open! Fox_core

let rounded x =
  Value.to_typed_tensor_exn Float32 x
  |> Tensor.Typed.map Float ~f:(fun x ->
    Float.round_decimal ~decimal_digits:4 (Float32.to_float x))
  |> Tensor.of_typed
;;

let%expect_test "a trainable cosine starts at identity, including the first byte" =
  let router = Chunking.Router.create ~width:2 in
  let x =
    Tensor.of_list2_exn
      Float32
      [ [ 1.s; 0.s ]; [ -3.s; 4.s ]; [ -3.s; 4.s ]; [ 4.s; 3.s ]; [ 0.6s; -0.8s ] ]
    |> Tensor.reshape ~dims:[: 1; 5; 2 :]
    |> Value.of_tensor
  in
  let run = Fox.jit ~result:`Host (Fox.vjp Chunking.Router.probabilities) in
  let cotangents =
    Tensor.Typed.create Float32 ~dims:[: 1; 5 :] 1.s |> Value.of_typed_tensor
  in
  let ~value:p, ~cotangent:(_, dx) = run router x ~cotangents in
  print_s [%message (rounded p : Tensor.t) (rounded dx : Tensor.t)];
  [%expect
    {|
    (("rounded p" ((1 0.8 0 0.5 0.5)))
     ("rounded dx" ((
       (0      -0.4)
       (-0.064 -0.048)
       (-0.08  -0.06)
       (0      0)
       (-0.4   -0.3)))))
    |}];
  let single = Fox.jit ~result:`Host Chunking.Router.probabilities in
  let first = eval ~f:(fun () -> Value.slice x ~dim:1 ~start:0 ~stop:1) in
  print_s [%sexp (single router first : Value.t)];
  [%expect {| (Tensor ((1)) (dims (1 1)) (type_ Float32)) |}]
;;

let probabilities =
  Tensor.of_list2_exn
    Float32
    [ [ 1.s; 0.2s; 0.8s; 0.5s; 0.75s ]; [ 1.s; 0.6s; 0.3s; 0.9s; 0.7s ] ]
  |> Value.of_tensor
;;

let features =
  Tensor.init Float32 ~dims:[: 2; 5; 1 :] ~f:(fun ix ->
    Float32.of_int ((5 * ix.:(0)) + ix.:(1) + 1))
  |> Value.of_tensor
;;

let%fox predict
  ~(slots : (int[@static]))
  ~(p : (Value.t[@shape [ batch; bytes ]]))
  (x : (Value.t[@shape [ batch; bytes; width ]]))
  : output:(Value.t[@shape [ batch; bytes; width ]]) * ratio:(Value.t[@shape []])
  =
  let boundaries = (Chunking.boundaries [@fox]) p in
  let ~routing, ~chunks =
    (Chunking.compact ~slots [@fox]) ~boundaries ~probabilities:p x
  in
  (* A small causal inner network where a reordering would be visible. *)
  let output = (Chunking.expand [@fox]) routing (Value.cumsum chunks ~dim:1) in
  let ratio = (Chunking.ratio_loss ~target:4. [@fox]) ~boundaries p in
  ~output, ~ratio
;;

let%fox objective
  ~(slots : (int[@static]))
  ~(p : (Value.t[@shape [ batch; bytes ]]))
  (x : (Value.t[@shape [ batch; bytes; width ]]))
  : (Value.t[@shape []])
  =
  let ~output, ~ratio = (predict ~slots [@fox]) ~p x in
  Value.add (Value.mean output) (Value.scale ratio 0.03)
;;

let%expect_test "ragged rows preserve order, smooth at boundaries and repeat between them"
  =
  let p = probabilities in
  let boundaries = Fox.jit ~result:`Host Chunking.boundaries p in
  let required = Fox.jit ~result:`Host Chunking.required_slots boundaries in
  print_s [%message (boundaries : Value.t) (required : Value.t)];
  [%expect
    {|
    ((boundaries (
       Tensor
       ((true false true  false true)
        (true true  false true  true))
       (dims (2 5))
       (type_ Bool)))
     (required (Tensor 4 Int64)))
    |}];
  let ~output, ~ratio = Fox.jit ~result:`Host (predict ~slots:4) ~p features in
  print_s [%message (rounded output : Tensor.t) (rounded ratio : Tensor.t)];
  [%expect
    {|
    (("rounded output" (
       ((0.9999) (0.9999)  (3.4)     (3.4)   (7.6))
       ((5.9994) (10.1998) (10.1998) (20.82) (28.646))))
     ("rounded ratio" 2.02))
    |}]
;;

(* Reference values computed with a left-to-right torch.autograd loop over selected rows.
   The confidence derivative reaches non-boundaries too, even though their encoder outputs
   do not enter the inner network. *)
let%expect_test "bucketing leaves the primal, straight-through and EMA gradients intact" =
  let p = probabilities in
  let show (~value:loss, ~gradient:(~p:dp, dx)) =
    print_s
      [%message (rounded loss : Tensor.t) (rounded dp : Tensor.t) (rounded dx : Tensor.t)]
  in
  eval ~f:(fun () -> (Fox.grad_and_value (objective ~slots:5) [@fox]) ~p features) |> show;
  [%expect
    {|
    (("rounded loss" 9.2871)
     ("rounded dp" (
       (0.1072 -0.0928 1.0222  -0.3328 1.3272)
       (0.6071 2.5183  -1.0128 3.6232  3.9898)))
     ("rounded dx" (
       ((0.5) (0)      (0.255) (0)     (0.075))
       ((0.5) (0.3148) (0)     (0.187) (0.07)))))
    |}];
  Fox.jit ~result:`Host (Fox.grad_and_value (objective ~slots:4)) ~p features |> show;
  [%expect
    {|
    (("rounded loss" 9.2871)
     ("rounded dp" (
       (0.1072 -0.0928 1.0222  -0.3328 1.3272)
       (0.6071 2.5183  -1.0128 3.6232  3.9898)))
     ("rounded dx" (
       ((0.5) (0)      (0.255) (0)     (0.075))
       ((0.5) (0.3148) (0)     (0.187) (0.07)))))
    |}]
;;

let%expect_test "an undersized bucket raises instead of losing the last chunk" =
  let run = Fox.jit ~result:`Host (predict ~slots:3) in
  require_does_raise (fun () -> run ~p:probabilities features);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;
