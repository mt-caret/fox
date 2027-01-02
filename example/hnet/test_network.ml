open! Core
open! Ox
open! Fox_core

let config = Network.Config.tiny
let model = Network.create ~config ~seed:123

let window =
  Tensor.indices
    [: 1; 10; 3; 9; 5; 4; 3; 1; 9; 9; 5; 3; 4; 4; 4; 4; 9; 3; 3; 4; 4; 4; 4; 9 :]
  |> Tensor.reshape ~dims:[: 2; 12 :]
  |> Value.of_tensor
;;

let slice x ~start ~stop = eval ~f:(fun () -> Value.slice x ~dim:1 ~start ~stop)
let tokens = slice window ~start:0 ~stop:11
let targets = slice window ~start:1 ~stop:12
let plan = Fox.jit ~result:`Host (Network.plan ~config)
let rounded x = Float.round_decimal x ~decimal_digits:5

let norm model =
  let squares = ref 0. in
  Network.tree_of_t model
  |> Value_tree.flatten
  |> List.iter ~f:(fun x ->
    Tensor.Typed.iter (Value.to_typed_tensor_exn Float32 x) ~f:(fun x ->
      let x = Float32.to_float x in
      squares := !squares +. (x *. x)));
  Float.sqrt !squares |> rounded
;;

(* The reference values use a separate serial torch.autograd recurrence and separate
   ragged inner sequences. The two rows retain seven and four chunks out of eleven bytes,
   spanning two state-space blocks per row. *)
let%expect_test "a compact byte model and its end-to-end gradient" =
  let ~boundaries, ~required = plan model.outer tokens in
  let slots = Value.to_i64_exn required |> I64.to_int_exn in
  print_s [%message (boundaries : Value.t) (slots : int)];
  [%expect
    {|
    ((boundaries
      (Tensor
       ((true false false true true false true true true false true)
        (true false false false true true false true false false false))
       (dims (2 11)) (type_ Bool)))
     (slots 7))
    |}];
  let%fox objective (weights : Network.t) : (Value.t[@shape []]) =
    let ~logits, ~ratio, ~fraction:_ =
      (Network.forward ~config ~slots [@fox]) ~boundaries weights tokens
    in
    let loss = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
    Value.add loss (Value.scale ratio 0.03)
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) model in
  let loss = Value.to_float_exn value |> rounded in
  print_s [%message (loss : float) ~gradient_norm:(norm gradient : float)];
  [%expect {| ((loss 5.57454) (gradient_norm 4.17933)) |}]
;;

let%expect_test "changing the future and the slot count preserves prefix logits" =
  let ~boundaries, ~required = plan model.outer tokens in
  let slots = Value.to_i64_exn required |> I64.to_int_exn in
  let compact = Fox.jit ~result:`Host (Network.forward ~config ~slots) in
  let ~logits, ~ratio:_, ~fraction:_ = compact ~boundaries model tokens in
  let compare bytes =
    let padded = Fox.jit ~result:`Host (Network.forward ~config ~slots:bytes) in
    let prefix x = slice x ~start:0 ~stop:bytes in
    let ~logits:expected, ~ratio:_, ~fraction:_ = padded model (prefix tokens) in
    let same =
      Tensor.allclose (Value.to_tensor_exn (prefix logits)) (Value.to_tensor_exn expected)
    in
    print_s [%message (bytes : int) (same : bool)]
  in
  compare 11;
  [%expect {| ((bytes 11) (same true)) |}];
  compare 5;
  [%expect {| ((bytes 5) (same true)) |}]
;;

let%expect_test "Bfloat16 outputs round the upstream gradient before the backward dots" =
  (* The inputs are representable in Bfloat16. The result 2.25 + 1/512 and the incoming
     gradient 1 + 3/1024 both need more precision. *)
  let matrix rows = Tensor.of_list2_exn Float32 rows |> Value.of_tensor in
  let x = matrix [ [ 1.5s; 1.s ] ] in
  let weight = matrix [ [ 1.5s ]; [ 0.001953125s ] ] in
  let cotangents = matrix [ [ 1.0029296875s ] ] in
  let show products =
    let f = Layers.linear ~products in
    let ~value, ~cotangent:(~weight:dw, dx) =
      Fox.jit ~result:`Host (Fox.vjp f) ~weight x ~cotangents
    in
    print_s
      [%message
        (products : Layers.products) (value : Value.t) (dw : Value.t) (dx : Value.t)]
  in
  show Bfloat16_inputs;
  [%expect
    {|
    ((products Bfloat16_inputs)
     (value (Tensor ((2.25195312)) (dims (1 1)) (type_ Float32)))
     (dw (Tensor ((1.5078125) (1)) (dims (2 1)) (type_ Float32)))
     (dx (Tensor ((1.5078125 0.001953125)) (dims (1 2)) (type_ Float32))))
    |}];
  show Bfloat16_products;
  [%expect
    {|
    ((products Bfloat16_products)
     (value (Tensor ((2.25)) (dims (1 1)) (type_ Float32)))
     (dw (Tensor ((1.5) (1)) (dims (2 1)) (type_ Float32)))
     (dx (Tensor ((1.5 0.001953125)) (dims (1 2)) (type_ Float32))))
    |}]
;;

module Affine = struct
  type t =
    { weight : Value.t [@shape [ width; width ]]
    ; bias : Value.t [@shape [ width ]]
    }
  [@@deriving fox]
end

module Stack = Layers.Stack (Affine)

let%expect_test "one matrix and one vector across two layers, with gradients in order" =
  let block ~weight ~bias : Affine.t =
    { weight = Value.of_tensor (Tensor.of_list2_exn Float [ [ weight ] ])
    ; bias = Value.of_tensor (Tensor.of_list Float [ bias ])
    }
  in
  let stack = Stack.create [: block ~weight:2. ~bias:3.; block ~weight:5. ~bias:7. :] in
  let%fox objective (stack : Stack.t) : (Value.t[@shape []]) =
    let init = Value.of_tensor (Tensor.of_list Float [ 11. ]) in
    Stack.fold stack ~layers:2 ~init ~f:(fun x { weight; bias } ->
      Value.add (Value.matmul x weight) bias)
    |> Value.sum
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) stack in
  let show stack =
    let field name =
      Value_tree.get_exn (Stack.tree_of_t stack) name |> Value_tree.to_value_exn
    in
    let weight = field "weight" in
    let bias = field "bias" in
    print_s [%message (weight : Value.t) (bias : Value.t)]
  in
  show stack;
  [%expect
    {|
    ((weight (Tensor ((2) (5)) (dims (2 1)) (type_ Float)))
     (bias (Tensor (3 7) (dims (2)) (type_ Float))))
    |}];
  print_s [%message (value : Value.t)];
  show gradient;
  [%expect
    {|
    (value (Tensor 132 Float))
    ((weight (Tensor ((55) (25)) (dims (2 1)) (type_ Float)))
     (bias (Tensor (5 1) (dims (2)) (type_ Float))))
    |}]
;;
