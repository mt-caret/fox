open! Core
open! Fox_core

let%expect_test "frozen attention needs no cuDNN tangent or pullback" =
  (* Build CUDA HLO on the CPU. Only the head is differentiated, even when the encoder
     uses the same initial data. *)
  let show ~mode ~time ~encode =
    let shape : Shape.t = { dims = [: 1; time; 1; 64 :]; type_ = T Bfloat16 } in
    let expr =
      build_expr
        (module Value)
        (module Value)
        ~in_tree_def:(Value_tree.Def.leaf_of_shape shape)
        ~f:(fun x ->
          let f head = Value.mul head (encode ~features:x ~head) in
          match mode with
          | `Reverse -> grad' ~x ~f:(fun head -> Value.sum (f head))
          | `Linearize ->
            let _, push = linearize' ~primals:x ~f in
            push x)
    in
    let ~computation:_, ~out_shapes, ~checked:capacity =
      Fox_jit.For_testing.lower_cuda expr
    in
    let calls =
      List.filter_map expr.equations ~f:(fun { op; var = _ } ->
        let open Option.Let_syntax in
        let%bind ~primitive, ~operands:_ = Op.as_custom op in
        match Fox_nn.For_testing.grouped_attention primitive with
        | Some direction ->
          Some
            [%sexp (direction : [ `Forward | `Backward of [ `Query | `Key | `Value ] ])]
        | None ->
          let%map ~direction, ~window:_ = Fox_nn.For_testing.packed_attention primitive in
          [%sexp (direction : [ `Forward | `Backward ])])
    in
    let head = (List.hd_exn out_shapes).dims in
    print_s [%message (calls : Sexp.t list) (head : int iarray) (capacity : bool)]
  in
  let group ~key features =
    (Fox_nn.fused_grouped_causal_attention () [@fox]) ~query:features ~key ~value:features
  in
  let group_frozen ~features ~head:_ = group ~key:features features in
  let packed ~features ~head:_ =
    let qkv =
      Value.reshape features ~dims:[: 1; 4; 1; 1; 64 :]
      |> Value.broadcast ~dims:[: 1; 4; 3; 1; 64 :]
    in
    (Fox_nn.fused_causal_attention ~dropout:0. [@fox]) qkv
  in
  show ~mode:`Reverse ~time:1 ~encode:group_frozen;
  [%expect {| ((calls (Forward)) (head (1 1 1 64)) (capacity false)) |}];
  show ~mode:`Linearize ~time:1 ~encode:group_frozen;
  [%expect {| ((calls (Forward)) (head (1 1 1 64)) (capacity false)) |}];
  show ~mode:`Reverse ~time:4 ~encode:packed;
  [%expect {| ((calls (Forward)) (head (1 4 1 64)) (capacity false)) |}];
  show ~mode:`Linearize ~time:4 ~encode:packed;
  [%expect {| ((calls (Forward)) (head (1 4 1 64)) (capacity false)) |}];
  show ~mode:`Reverse ~time:4 ~encode:(fun ~features ~head:_ ->
    let starts =
      Value.of_tensor (Tensor.of_lit Bool false) |> Value.broadcast ~dims:[: 1; 4 :]
    in
    (Fox_nn.fused_document_attention ~slots_per_row:2 () [@fox])
      ~document_starts:starts
      ~query:features
      ~key:(Value.neg features)
      ~value:features);
  [%expect {| ((calls (Forward)) (head (1 4 1 64)) (capacity true)) |}];
  show ~mode:`Reverse ~time:4 ~encode:(fun ~features ~head -> group ~key:head features);
  [%expect {| ((calls (Forward (Backward Key))) (head (1 4 1 64)) (capacity false)) |}]
;;

let operand_name = function
  | Expr.Atom.Var var -> var.name
  | Value _ -> "constant"
;;

let%expect_test "Save_products reuses segment metadata for every attention gradient" =
  let%fox attention (x : (Value.t[@shape [ batch; time; heads; depth ]]))
    : (Value.t[@shape []])
    =
    let kv = Value.slice x ~dim:2 ~start:0 ~stop:1 in
    (* Build the document mask inside the checkpoint. Replay would give the backward calls
       a distinct operand for segment construction and the capacity check. *)
    let scores = Value.sum x ~dims:(`Just [ 2; 3 ]) in
    let starts = Value.gt scores (Value.neg scores) in
    let y =
      (Fox_nn.fused_document_attention ~slots_per_row:2 () [@fox])
        ~document_starts:starts
        ~query:x
        ~key:kv
        ~value:kv
    in
    Value.sum (Value.mul y y)
  in
  let show policy =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 1; 8; 2; 8 :]; type_ = T Bfloat16 }
    in
    let expr =
      Fox.Fn.trace (Fox.grad_and_value (Fox.remat ~policy attention)) ~in_tree_def
    in
    let ~computation, ~out_shapes:_, ~checked = Fox_jit.For_testing.lower_cuda expr in
    (* Each construction of the segment metadata sorts twice. *)
    let sorts =
      Openxla.Computation.to_hlo_text computation
      |> String.split_lines
      |> List.count ~f:(String.is_substring ~substring:" sort(")
    in
    let calls =
      List.filter_map expr.equations ~f:(fun { var; op } ->
        let open Option.Let_syntax in
        let%bind ~primitive, ~operands = Op.as_custom op in
        let%map direction = Fox_nn.For_testing.grouped_attention primitive in
        let inputs = Iarray.map operands ~f:operand_name in
        let barrier = Map.mem expr.replay_blocks var in
        [%message
          ""
            (direction : [ `Forward | `Backward of [ `Query | `Key | `Value ] ])
            (inputs : string iarray)
            (barrier : bool)])
    in
    print_s [%message (checked : bool) (sorts : int) (calls : Sexp.t list)]
  in
  show `Recompute;
  [%expect
    {|
    ((checked true) (sorts 4)
     (calls
      (((direction Forward) (inputs (v_0 v_1 v_1 v_6)) (barrier false))
       ((direction Forward) (inputs (v_0 v_16 v_16 v_21)) (barrier true))
       ((direction (Backward Query)) (inputs (v_0 v_16 v_16 v_21 v_25))
        (barrier true))
       ((direction (Backward Key)) (inputs (v_0 v_16 v_16 v_21 v_25))
        (barrier true))
       ((direction (Backward Value)) (inputs (v_0 v_16 v_16 v_21 v_25))
        (barrier true)))))
    |}];
  show `Save_products;
  [%expect
    {|
    ((checked true) (sorts 2)
     (calls
      (((direction Forward) (inputs (v_0 v_1 v_1 v_6)) (barrier false))
       ((direction (Backward Query)) (inputs (v_0 v_1 v_1 v_6 v_18))
        (barrier false))
       ((direction (Backward Key)) (inputs (v_0 v_1 v_1 v_6 v_18))
        (barrier false))
       ((direction (Backward Value)) (inputs (v_0 v_1 v_1 v_6 v_18))
        (barrier false)))))
    |}]
;;

let%expect_test "sliding dropout shares its projected QKV and seed with the pullback" =
  let%fox objective (x : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
    : (Value.t[@shape []])
    =
    let qkv = Value.neg x in
    let key = Value.of_i64 #42L in
    let y = (Fox_nn.fused_sliding_attention ~dropout:0.2 ~window:2 [@fox]) ~key qkv in
    Value.sum (Value.mul y y)
  in
  let in_tree_def =
    Value_tree.Def.leaf_of_shape { dims = [: 1; 8; 3; 2; 64 :]; type_ = T Bfloat16 }
  in
  let expr =
    Fox.Fn.trace
      (Fox.grad_and_value (Fox.remat ~policy:`Save_products objective))
      ~in_tree_def
  in
  let ~computation:_, ~out_shapes:_, ~checked = Fox_jit.For_testing.lower_cuda expr in
  let calls =
    List.filter_map expr.equations ~f:(fun { var; op } ->
      let open Option.Let_syntax in
      let%bind ~primitive, ~operands = Op.as_custom op in
      let%map ~direction, ~window = Fox_nn.For_testing.packed_attention primitive in
      let inputs = Iarray.map operands ~f:operand_name in
      let barrier = Map.mem expr.replay_blocks var in
      [%message
        ""
          (direction : [ `Forward | `Backward ])
          (window : int option)
          (inputs : string iarray)
          (barrier : bool)])
  in
  print_s [%message (checked : bool) (calls : Sexp.t list)];
  [%expect
    {|
    ((checked false)
     (calls
      (((direction Forward) (window (2)) (inputs (v_1 c_0)) (barrier false))
       ((direction Backward) (window (2)) (inputs (v_1 c_0 v_13))
        (barrier false)))))
    |}]
;;

let%expect_test "rotary can overwrite only an unshared attention gradient" =
  let table = Fox_nn.Rotary.create ~time:8 ~depth:64 () in
  let prepare = Fox_nn.Rotary.fused_qkv ~eps:1e-6 ~query_scale:0.5 table in
  let%fox loss (qkv : (Value.t[@shape [ 1; 8; 3; 2; 64 ]])) : (Value.t[@shape []]) =
    Value.sum ((Fox_nn.fused_causal_attention ~dropout:0. [@fox]) qkv)
  in
  let%fox objective (x : (Value.t[@shape [ 1; 8; 3; 2; 64 ]])) : (Value.t[@shape []]) =
    (loss [@fox]) ((prepare [@fox]) x)
  in
  let%fox other (x : (Value.t[@shape [ 1; 8; 3; 2; 64 ]])) : (Value.t[@shape []]) =
    (* Another rotary pullback is a private buffer too. It lacks the cuDNN contract. *)
    Value.sum ((prepare [@fox]) ((prepare [@fox]) x))
  in
  let%fox shared (x : (Value.t[@shape [ 1; 8; 3; 2; 64 ]]))
    : (Value.t[@shape [ 1; 8; 3; 2; 64 ]])
    =
    let packed = (prepare [@fox]) x in
    let cotangents = (Fox.grad loss [@fox]) packed in
    let ~value:_, ~cotangent = (Fox.vjp prepare [@fox]) x ~cotangents in
    Value.add cotangent cotangents
  in
  let show f =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 1; 8; 3; 2; 64 :]; type_ = T Bfloat16 }
    in
    let expr = Fox.Fn.trace f ~in_tree_def in
    let ~computation, ~out_shapes:_, ~checked:_ = Fox_jit.For_testing.lower_cuda expr in
    let aliases =
      Openxla.Computation.to_hlo_text computation
      |> String.split_lines
      |> List.filter ~f:(String.is_substring ~substring:{|name = "qkv_backward"|})
      |> List.map
           ~f:(String.is_substring ~substring:"output_to_operand_aliasing={{0}: (3, {})}")
    in
    print_s [%message (aliases : bool list)]
  in
  show (Fox.grad objective);
  [%expect {| (aliases (true)) |}];
  show shared;
  [%expect {| (aliases (false)) |}];
  show (Fox.grad other);
  [%expect {| (aliases (false false)) |}]
;;
