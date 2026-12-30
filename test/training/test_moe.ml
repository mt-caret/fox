open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core
module Moe = Fox_nn.Moe

let floats ~dims xs = Tensor.of_list Float xs |> Tensor.reshape ~dims |> Value.of_tensor

let flat x =
  let t = Value.to_tensor_exn x in
  Tensor.reshape t ~dims:[: Tensor.length t :]
;;

let%expect_test "a block can start with padding from the previous expert" =
  let x = floats ~dims:[: 1; 4; 1 :] [ 5.; 2.; 7.; 11. ] in
  let indices =
    Tensor.of_list Int64 [ 2L; 1L; 0L; 1L ]
    |> Tensor.reshape ~dims:(Value.dims x)
    |> Value.of_tensor
  in
  let dispatch = Fox.jit ~result:`Host (Moe.dispatch ~experts:3 ~block_size:3) in
  let ~blocks, ~expert_ids, ~order = dispatch ~indices x in
  print_s
    [%message
      ""
        ~blocks:(Value.to_tensor_exn blocks : Tensor.t)
        ~expert_ids:(Value.to_tensor_exn expert_ids : Tensor.t)
        ~order:(Value.to_tensor_exn order : Tensor.t)];
  [%expect
    {|
    ((blocks (
       ((7) (0)  (0))
       ((2) (11) (0))
       ((0) (5)  (0))))
     (expert_ids (0 1 2))
     (order (
       (2 4 5)
       (1 3 6)
       (7 0 8))))
    |}];
  let weight = floats ~dims:[: 3; 1; 1 :] [ 1.; 10.; 100. ] in
  let weights = floats ~dims:(Value.dims x) [ 1.; 1.; 1.; 1. ] in
  let result =
    eval ~f:(fun () ->
      (Moe.linear [@fox]) ~expert_ids ~weight blocks
      |> (Moe.combine [@fox]) ~weights ~order)
  in
  print_s [%sexp (flat result : Tensor.t)];
  [%expect {| (500 20 7 110) |}]
;;

let%expect_test "balance counts assignments per sequence and differentiates probabilities"
  =
  let logits = floats ~dims:[: 2; 1; 2 :] [ Float.log 3.; 0.; 0.; Float.log 3. ] in
  let%fox balance (x : (Value.t[@shape [ batch; time; experts ]])) : (Value.t[@shape []]) =
    let ~balance, .. = (Moe.top_k ~k:1 [@fox]) x in
    balance
  in
  let run = Fox.jit ~result:`Host (Fox.grad_and_value balance) in
  let ~value, ~gradient = run logits in
  let rounded x =
    Value.to_typed_tensor_exn Float x
    |> Tensor.Typed.map Float ~f:(Float.round_decimal ~decimal_digits:6)
    |> Tensor.of_typed
  in
  print_s
    [%message
      "" ~balance:(rounded value : Tensor.t) ~gradient:(rounded gradient : Tensor.t)];
  [%expect
    {|
    ((balance 1.5)
     (gradient (
       ((0.1875  -0.1875))
       ((-0.1875 0.1875)))))
    |}];
  let run = Fox.jit ~result:`Host (Moe.top_k ~k:2) in
  let ~weights, ~indices, ~balance =
    run (floats ~dims:[: 1; 1; 4 :] [ 0.; 0.; 0.; 0. ])
  in
  print_s [%message (weights : Value.t) (indices : Value.t) (balance : Value.t)];
  [%expect
    {|
    ((weights (Tensor (((0.25 0.25))) (dims (1 1 2)) (type_ Float)))
     (indices (Tensor (((0 1))) (dims (1 1 2)) (type_ Int64)))
     (balance (Tensor 1 Float)))
    |}]
;;

let%fox project
  ~(block_size : (int[@static]))
  ~(weight : (Value.t[@shape [ experts; width; outputs ]]))
  ~(logits : (Value.t[@shape [ batch; time; experts ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let experts = (Value.dims weight).:(0) in
  let ~weights, ~indices, .. = (Moe.top_k ~k:2 [@fox]) logits in
  let ~blocks, ~expert_ids, ~order =
    (Moe.dispatch ~experts ~block_size [@fox]) ~indices x
  in
  (Moe.linear [@fox]) ~expert_ids ~weight blocks |> (Moe.combine [@fox]) ~weights ~order
;;

let%expect_test "computed expert IDs need no device check in either pass" =
  let%fox loss
    ~(weight : (Value.t[@shape [ 4; 1; 1 ]]))
    ~(logits : (Value.t[@shape [ batch; time; 4 ]]))
    (x : (Value.t[@shape [ batch; time; 1 ]]))
    : (Value.t[@shape []])
    =
    (project ~block_size:3 [@fox]) ~weight ~logits x |> Value.sum
  in
  let weight = floats ~dims:[: 4; 1; 1 :] [ 1.; 2.; 3.; 4. ] in
  let logits = Value.of_tensor (Tensor.zeros ~dims:[: 1; 4; 4 :]) in
  let x = floats ~dims:[: 1; 4; 1 :] [ 1.; 2.; 3.; 4. ] in
  let transfers = Fox_jit.Transfers.create () in
  let ~value, ~gradient:(~weight, ~logits, dx) =
    Fox.jit ~transfers (Fox.grad_and_value loss) ~weight ~logits x
  in
  let downloads = Fox_jit.Transfers.downloads transfers in
  print_s [%message (downloads : int) (value : Value.t) (dx : Value.t)];
  List.iter [ value; weight; logits; dx ] ~f:Fox_jit.release;
  [%expect
    {|
    ((downloads 0)
     (value (Tensor 7.5 Float))
     (dx (
       Tensor
       ((
         (0.75)
         (0.75)
         (0.75)
         (0.75)))
       (dims (1 4 1))
       (type_ Float))))
    |}]
;;

let%expect_test "every token can select the same two experts across many blocks" =
  let x = floats ~dims:[: 1; 7; 1 :] [ 1.; 2.; 3.; 4.; 5.; 6.; 7. ] in
  let weight = floats ~dims:[: 4; 1; 1 :] [ 1.; 3.; 5.; 7. ] in
  let logits = Value.of_tensor (Tensor.zeros ~dims:[: 1; 7; 4 :]) in
  let%fox total
    ~(block_size : (int[@static]))
    ~(weight : (Value.t[@shape [ 4; 1; 1 ]]))
    (x : (Value.t[@shape [ 1; 7; 1 ]]))
    : (Value.t[@shape []])
    =
    (project ~block_size [@fox]) ~weight ~logits x |> Value.sum
  in
  let run block_size =
    let objective = Fox.grad_and_value (total ~block_size) in
    let ~value, ~gradient:(~weight, inputs) = Fox.jit ~result:`Host objective ~weight x in
    print_s
      [%message
        (block_size : int)
          ~value:(Value.to_float_exn value : float)
          ~weight_gradient:(flat weight : Tensor.t)
          ~input_gradient:(flat inputs : Tensor.t)]
  in
  run 1;
  [%expect
    {|
    ((block_size 1)
     (value      28)
     (weight_gradient (7 7 0 0))
     (input_gradient (1 1 1 1 1 1 1)))
    |}];
  run 3;
  [%expect
    {|
    ((block_size 3)
     (value      28)
     (weight_gradient (7 7 0 0))
     (input_gradient (1 1 1 1 1 1 1)))
    |}];
  run 10;
  [%expect
    {|
    ((block_size 10)
     (value      28)
     (weight_gradient (7 7 0 0))
     (input_gradient (1 1 1 1 1 1 1)))
    |}]
;;

let%expect_test "a grouped projection scales with selected rows plus bounded padding" =
  let weight = Value.of_tensor (Tensor.zeros ~dims:[: 16; 8; 12 :]) in
  let logits = Value.of_tensor (Tensor.zeros ~dims:[: 4; 64; 16 :]) in
  let f = (project ~block_size:16 [@fox]) ~weight ~logits in
  let expr = build_expr' ~f ~in_dims:[: 4; 64; 8 :] in
  List.iter expr.equations ~f:(fun eq ->
    match eq.op with
    | Matmul _ ->
      let shapes = List.map (Op.to_list eq.op) ~f:Expr.Atom.dims in
      let rows = List.hd_exn shapes in
      print_s
        [%message
          (shapes : int iarray list)
            ~selected_rows:(4 * 64 * 2 : int)
            ~processed_rows:(rows.:(0) * rows.:(1) : int)
            ~dense_rows:(4 * 64 * 16 : int)]
    | _ -> ());
  [%expect
    {|
    ((shapes (
       (47 16 8)
       (47 8  12)))
     (selected_rows  512)
     (processed_rows 752)
     (dense_rows     4096))
    |}]
;;

let%expect_test "the router tangent agrees with a perturbation away from ties" =
  let x = floats ~dims:[: 1; 2; 1 :] [ 1.; -2. ] in
  let weight = floats ~dims:[: 3; 1; 1 :] [ 0.5; 2.; 1. ] in
  let logits = floats ~dims:[: 1; 2; 3 :] [ -1.; 0.; 0.5; 2.; -1.; 1. ] in
  let direction = floats ~dims:[: 1; 2; 3 :] [ 1.; -1.; 2.; 2.; 1.; 0. ] in
  let%fox objective (logits : (Value.t[@shape [ 1; 2; 3 ]])) : (Value.t[@shape []]) =
    (project ~block_size:2 [@fox]) ~weight ~logits x |> Value.sum
  in
  let shift amount =
    eval ~f:(fun () ->
      (objective [@fox]) (Value.add logits (Value.scale direction amount)))
    |> Value.to_float_exn
  in
  let round = Float.round_decimal ~decimal_digits:7 in
  let ~tangent, .. =
    Fox.jit ~result:`Host (Fox.jvp objective) logits ~tangents:direction
  in
  let numerical = (shift 1e-5 -. shift (-1e-5)) /. 2e-5 in
  print_s
    [%message
      ""
        ~jvp:(round (Value.to_float_exn tangent) : float)
        ~finite_difference:(round numerical : float)];
  [%expect
    {|
    ((jvp               -0.2790528)
     (finite_difference -0.2790528))
    |}]
;;

let%expect_test "Bfloat16 routing keeps the auxiliary loss in Float32" =
  let logits =
    Tensor.zeros_of_shape { dims = [: 1; 1; 2 :]; type_ = T Bfloat16 } |> Value.of_tensor
  in
  let ~weights, ~balance, .. = Fox.jit ~result:`Host (Moe.top_k ~k:1) logits in
  print_s [%message (weights : Value.t) (balance : Value.t)];
  [%expect
    {|
    ((weights (Tensor (((0.5))) (dims (1 1 1)) (type_ Bfloat16)))
     (balance (Tensor 1 Float32)))
    |}]
;;

let%expect_test "dispatch checks even the first ID of a partially padded block" =
  let x = floats ~dims:[: 1; 2; 1 :] [ 3.; 1. ] in
  let indices =
    Tensor.of_list Int64 [ -1L; 0L ]
    |> Tensor.reshape ~dims:(Value.dims x)
    |> Value.of_tensor
  in
  let run = Fox.jit ~result:`Host (Moe.dispatch ~experts:2 ~block_size:4) in
  require_does_raise (fun () -> run ~indices x);
  [%expect {| (Invalid_argument "index -1 out of bounds for size 2") |}]
;;
