open! Core
open! Fox_core

let config : Network.Config.t =
  { context = 4
  ; width = 8
  ; heads = 2
  ; layers = 2
  ; vocabulary = 3
  ; fused_attention = false
  ; fused_layer_norm = false
  ; bf16_residual = false
  ; tanh_gelu = false
  ; online_loss = false
  ; dropout = 0.2
  }
;;

let weights = Network.create ~config ~seed:1337

let ids values =
  Tensor.indices values
  |> Tensor.reshape ~dims:[: 1; Iarray.length values :]
  |> Value.of_tensor
;;

let rounded x =
  Value.to_typed_tensor_exn Float32 x
  |> Tensor.Typed.map Float ~f:(fun x ->
    Float.round_decimal ~decimal_digits:4 (Float32.to_float x))
  |> Tensor.of_typed
;;

let%expect_test "the same prefix gives the same logits, with no key at evaluation" =
  let predict = Fox.jit ~result:`Host (Network.forward ~config ~bf16:false) in
  let run tokens =
    let ids = ids tokens in
    let y = predict weights ids in
    let eager =
      eval ~f:(fun () -> (Network.forward ~config ~bf16:false [@fox]) weights ids)
    in
    if not (Tensor.allclose (Value.to_tensor_exn y) (Value.to_tensor_exn eager))
    then raise_s [%message (y : Value.t) (eager : Value.t)];
    print_s [%sexp (rounded y : Tensor.t)]
  in
  run [: 0; 1 :];
  [%expect {| (((0.0547 0.0489 0.0715) (-0.0721 0.1254 0.0138))) |}];
  run [: 0; 1; 2; 1 :];
  [%expect
    {|
    (((0.0547 0.0489 0.0715) (-0.0721 0.1254 0.0138) (-0.0097 0.0424 0.0272)
      (-0.0851 0.1273 0.0025)))
    |}]
;;

let%expect_test "a shared candidate set changes only the output rows" =
  let predict = Fox.jit ~result:`Host (Network.sampled_logits ~config ~bf16:false) in
  let run values =
    let candidate_ids = Value.indices values in
    let logits = predict ~candidate_ids weights (ids [: 0; 1 :]) in
    print_s [%sexp (rounded logits : Tensor.t)]
  in
  run [: 2; 0 :];
  [%expect {| (((0.0715 0.0547) (0.0138 -0.0721))) |}];
  run [: 1; 2 :];
  [%expect {| (((0.0489 0.0715) (0.1254 0.0138))) |}]
;;

let%expect_test "each training key selects new dropout masks within one executable" =
  let run = Fox.jit ~result:`Host (Network.forward ~config ~bf16:false) in
  let ids = ids [: 0; 1 :] in
  let show ~seed =
    let key = Fox_random.device_key (Fox_random.key seed) in
    let logits = run ~key weights ids in
    print_s [%message (seed : int) (rounded logits : Tensor.t)]
  in
  show ~seed:12;
  [%expect
    {|
    ((seed 12)
     ("rounded logits" (((0.0346 -0.0069 0.0396) (-0.0694 0.1276 0.0172)))))
    |}];
  show ~seed:13;
  [%expect
    {|
    ((seed 13)
     ("rounded logits" (((0.0336 0.0638 0.0638) (-0.0731 0.1224 0.001)))))
    |}];
  show ~seed:12;
  [%expect
    {|
    ((seed 12)
     ("rounded logits" (((0.0346 -0.0069 0.0396) (-0.0694 0.1276 0.0172)))))
    |}]
;;

let%expect_test "mixed products differentiate through a variable number of blocks" =
  let ids = ids [: 0; 1; 2; 1 :] in
  let key = Fox_random.device_key (Fox_random.key 12) in
  let run ~bf16_residual layers =
    let config = { config with layers; bf16_residual } in
    let weights = Network.create ~config ~seed:1337 in
    let%fox loss (weights : Network.t) : (Value.t[@shape []]) =
      (Network.forward ~config ~bf16:true [@fox]) ~key weights ids |> Value.sum
    in
    let in_tree_def = Network.tree_of_t weights |> Value_tree.to_def in
    let expr = Fox.Fn.trace loss ~in_tree_def in
    let activation_adds =
      List.filter_map expr.equations ~f:(fun { var; op } ->
        match op with
        | Binary (Add, _, _) when [%equal: int iarray] var.shape.dims [: 1; 4; 8 :] ->
          Some var.shape.type_
        | _ -> None)
    in
    let run = Fox.jit ~result:`Host (Fox.grad_and_value loss) in
    let ~value, ~gradient = run weights in
    let leaves = Network.tree_of_t gradient |> Value_tree.flatten in
    let parameters =
      List.sum (module Int) leaves ~f:(fun x ->
        Iarray.fold (Value.dims x) ~init:1 ~f:( * ))
    in
    let types =
      List.map leaves ~f:Value.type_ |> List.dedup_and_sort ~compare:Type.Packed.compare
    in
    print_s
      [%message
        (layers : int)
          (parameters : int)
          (types : Type.Packed.t list)
          (activation_adds : Type.Packed.t list)
          (rounded value : Tensor.t)]
  in
  run ~bf16_residual:false 1;
  [%expect
    {|
    ((layers 1) (parameters 848) (types (Float32))
     (activation_adds (Float32 Float32 Float32)) ("rounded value" 0.2189))
    |}];
  run ~bf16_residual:false 2;
  [%expect
    {|
    ((layers 2) (parameters 1632) (types (Float32))
     (activation_adds (Float32 Float32 Float32 Float32 Float32))
     ("rounded value" 0.1985))
    |}];
  run ~bf16_residual:true 2;
  [%expect
    {|
    ((layers 2) (parameters 1632) (types (Float32))
     (activation_adds (Float32 Bfloat16 Bfloat16 Bfloat16 Bfloat16))
     ("rounded value" 0.1986))
    |}]
;;
