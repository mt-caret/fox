open! Core
open! Ox
open! Fox_core

let config = Model.Config.tiny

let tokens data =
  Tensor.indices data |> Tensor.reshape ~dims:[: 2; 6 :] |> Value.of_tensor
;;

let inputs = tokens [: 1; 0; 4; 7; 2; 5; 9; 10; 7; 9; 13; 13 :]
let targets = tokens [: 0; 4; 7; 2; 5; 11; 10; 7; 9; 13; 13; 20 :]

let%fox loss (params : Model.t) : (Value.t[@shape []]) =
  (Model.loss ~config [@fox]) params ~inputs ~targets
;;

let%expect_test "the sampled bias gradient goes back to the original token IDs" =
  let params = Model.create ~copy_head:false ~config ~seed:42 ~bias:true in
  let classes = Tensor.indices [: 5; 0; 3; 2 :] |> Value.of_tensor in
  let targets = tokens [: 0; 0; 2; 1; 0; 0; 1; 0; 2; 2; 0; 1 :] in
  let%fox objective (params : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config [@fox]) ~classes params ~inputs ~targets
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) params in
  let loss = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:5 in
  print_s [%message (loss : float)];
  [%expect {| (loss 1.38629) |}];
  let { Model.Bias.head; attention = _; up = _; down = _; narrow = _ } =
    Option.value_exn gradient.auxiliary.bias
  in
  let bias = Value.to_tensor_exn head in
  let nonzero =
    List.filter_map (List.range 0 config.vocabulary) ~f:(fun token ->
      let g = Tensor.get_exn Float32 bias [: token :] |> Float32.to_float in
      let g = Float.round_decimal g ~decimal_digits:5 in
      if Float.equal g 0. then None else Some (token, g))
  in
  print_s [%sexp (nonzero : (int * float) list)];
  [%expect {| ((2 0.25) (5 -0.25)) |}]
;;

let%expect_test "the training copy pullback agrees with the differentiable loss" =
  let config = { config with vocabulary = 4; bf16 = true } in
  let params = Model.create ~config ~bias:true ~copy_head:true ~seed:42 in
  let bias = Option.value_exn params.auxiliary.bias in
  let row =
    Tensor.indices [: 0 :] |> Tensor.reshape ~dims:[: 1; 1 :] |> Value.of_tensor
  in
  (* Include every class with unit inclusion probability. This exercises the BF16 training
     correction on CPU while retaining the ordinary validation formula. *)
  let classes =
    Tensor.indices [: 0; 1; 2; 3 :] |> Tensor.reshape ~dims:[: 1; 4 :] |> Value.of_tensor
  in
  let log_inverse =
    Tensor.Typed.F32.create ~dims:[: 1; 4 :] #0.s |> Value.of_typed_tensor
  in
  let%fox objective ~(training : (bool[@static])) (head : (Value.t[@shape [ 4 ]]))
    : (Value.t[@shape []])
    =
    let auxiliary = { params.auxiliary with bias = Some { bias with head } } in
    let params = { params with auxiliary } in
    match training with
    | false -> (Model.loss ~config [@fox]) params ~inputs:row ~targets:row
    | true ->
      let config = { config with online_loss = true } in
      let ~loss, ~peaks:_ =
        (Model.loss_and_peaks ~config ~first_order:true [@fox])
          ~classes
          ~log_inverse
          params
          ~inputs:row
          ~targets:row
      in
      loss
  in
  (* The only visible token matches. At zero logits the correct token and the copy gate
     each supply half its probability. *)
  let show ~training =
    let ~value, ~gradient =
      Fox.jit ~result:`Host (Fox.grad_and_value (objective ~training)) bias.head
    in
    let loss = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:5 in
    print_s [%message (loss : float) (gradient : Value.t)]
  in
  show ~training:false;
  [%expect
    {|
    ((loss 0.69315)
     (gradient (Tensor (-0.25 0.25 0.25 -0.25) (dims (4)) (type_ Float32))))
    |}];
  show ~training:true;
  [%expect
    {|
    ((loss 0.69315)
     (gradient (Tensor (-0.25 0.25 0.25 -0.25) (dims (4)) (type_ Float32))))
    |}];
  (* Along the target logit the normalizer contributes 3/16 to the curvature.
     Differentiating the posterior subtracts 1/4, leaving -1/16. *)
  let tangents = Tensor.of_list Float32 [ 1.s; 0.s; 0.s; 0.s ] |> Value.of_tensor in
  let push = Fox.jit ~result:`Host (Fox.jvp (Fox.grad (objective ~training:false))) in
  let ~value:_, ~tangent = push bias.head ~tangents in
  print_s [%sexp (tangent : Value.t)];
  [%expect {| (Tensor (-0.0625 -0.0625 -0.0625 0.1875) (dims (4)) (type_ Float32)) |}]
;;

let%expect_test "one label index can stand for different tokens across groups" =
  let config = { config with vocabulary = 6 } in
  let params = Model.create ~config ~seed:42 ~bias:true ~copy_head:false in
  let bias = Option.value_exn params.auxiliary.bias in
  let inputs = Tensor.of_list2_exn Int64 [ [ 2L ]; [ 3L ] ] |> Value.of_tensor in
  let targets = Tensor.of_list2_exn Int64 [ [ 0L ]; [ 0L ] ] |> Value.of_tensor in
  let%fox objective
    ~(classes : (Value.t[@shape [ groups; 4 ]]))
    (head : (Value.t[@shape [ 6 ]]))
    : (Value.t[@shape []])
    =
    let auxiliary = { params.auxiliary with bias = Some { bias with head } } in
    let ~loss, ~peaks:_ =
      (Model.loss_and_peaks ~config ~first_order:true [@fox])
        ~classes
        { params with auxiliary }
        ~inputs
        ~targets
    in
    loss
  in
  let show rows =
    let classes = Tensor.of_list2_exn Int64 rows |> Value.of_tensor in
    let%fox loss (head : (Value.t[@shape [ 6 ]])) : (Value.t[@shape []]) =
      (objective [@fox]) ~classes head
    in
    let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value loss) bias.head in
    let loss = Float.round_decimal ~decimal_digits:5 (Value.to_float_exn value) in
    let gradient =
      let head = Value.to_tensor_exn gradient in
      List.init config.vocabulary ~f:(fun i ->
        Tensor.get_exn Float32 head [: i :]
        |> Float32.to_float
        |> Float.round_decimal ~decimal_digits:5)
    in
    print_s [%message (loss : float) (gradient : float list)]
  in
  let first = [ 0L; 1L; 2L; 3L ] in
  show [ first ];
  [%expect {| ((loss 1.38629) (gradient (-0.75 0.25 0.25 0.25 0 0))) |}];
  (* Both groups touch token 1, as a negative and a positive respectively. *)
  show [ first; [ 1L; 2L; 3L; 4L ] ];
  [%expect {| ((loss 1.38629) (gradient (-0.375 -0.25 0.25 0.25 0.125 0))) |}]
;;

let%expect_test "the zero classifier starts uniform, then gradients reach all six banks" =
  let run = Fox.jit ~result:`Host (Fox.grad_and_value loss) in
  let show p =
    let ~value, ~gradient = run p in
    let norm x =
      eval ~f:(fun () -> Value.mul x x |> Value.sum |> Value.sqrt)
      |> Value.to_float_exn
      |> Float.round_decimal ~decimal_digits:4
    in
    let { Model.matrices = { attention; narrow = _; compact = _; up; down }
        ; auxiliary =
            { embedding
            ; head
            ; gains
            ; bias = _
            ; pointer = _
            ; token_values = _
            ; ngram_projection = _
            }
        }
      =
      gradient
    in
    let loss = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:5 in
    print_s
      [%message
        (loss : float)
          ~attention:(norm attention : float)
          ~up:(norm up : float)
          ~down:(norm down : float)
          ~embedding:(norm embedding : float)
          ~head:(norm head : float)
          ~gains:(norm gains : float)]
  in
  let init = Model.create ~copy_head:false ~config ~seed:109 ~bias:false in
  show init;
  [%expect
    {|
    ((loss 3.46574) (attention 0) (up 0) (down 0) (embedding 0) (head 1.1189)
     (gains 0))
    |}];
  (* Exercise every projection with nonzero weights. Reference numbers from a separate
     Float32 implementation using PyTorch scaled_dot_product_attention. *)
  let params =
    let index = ref 0 in
    Model.tree_of_t init
    |> Value_tree.map ~f:(fun x ->
      Int.incr index;
      Fox_random.normal
        ~type_:Float32
        ~dims:(Value.dims x)
        ~std:0.18
        (Fox_random.key !index))
    |> Model.t_of_tree
  in
  let gains = Tensor.Typed.F32.create ~dims:[: 6; 16 :] #1.1s |> Value.of_typed_tensor in
  let params = { params with auxiliary = { params.auxiliary with gains } } in
  show params;
  [%expect
    {|
    ((loss 3.70143) (attention 0.8524) (up 1.1649) (down 1.0207)
     (embedding 1.5527) (head 1.2933) (gains 0.3433))
    |}];
  (* Lookahead targets supervise the same causal logits. Change every token after the
     third and compare the distributions at the first three positions. *)
  let altered = tokens [: 1; 0; 4; 1; 2; 3; 9; 10; 7; 1; 2; 3 :] in
  let run = Fox.jit ~result:`Host (Model.forward ~config) in
  let original = run params inputs in
  let changed = run params altered in
  let error =
    eval ~f:(fun () ->
      let delta = Value.sub original changed |> Value.slice ~dim:1 ~start:0 ~stop:3 in
      Value.mul delta delta |> Value.sum)
  in
  print_s [%message "" ~prefix_squared_error:(Value.to_float_exn error : float)];
  [%expect {| (prefix_squared_error 0) |}]
;;

(* Ensure the backward pass reaches the initially zero classifier and projections. *)
let perturb params =
  Model.tree_of_t params
  |> Value_tree.map ~f:(fun x ->
    let dims = Value.dims x in
    let n = Iarray.fold dims ~init:1 ~f:Int.( * ) in
    let offset =
      Tensor.Typed.F32.init_flat ~dims ~f:(fun i ->
        let value = 0.05 *. Float.sin (Float.of_int (i + n)) in
        F32.of_f64 (F64.unbox value))
      |> Value.of_typed_tensor
    in
    eval ~f:(fun () -> Value.add x offset))
  |> Model.t_of_tree
;;

let%expect_test "mixed9 keeps the active mixed blocks, including sparse gradients" =
  let base = { config with narrow_window = Some 3 } in
  let full = Model.Config.mixed base in
  let nine = Model.Config.mixed9 base in
  let create config = Model.create ~config ~bias:true ~copy_head:true ~seed:317 in
  let params = create nine in
  let slots = [: 0; 1; 2; 3; 4; 5; 7; 9; 10 :] in
  let close ~expected actual =
    Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual)
  in
  let expected =
    let up = (create full).matrices.up in
    eval ~f:(fun () -> Value.gather up ~dim:0 ~indices:(Value.indices slots))
  in
  print_s
    [%message
      ""
        ~attention:
          (nine.attention_layers : [ `All | `At of (int * [ `Wide | `Narrow ]) iarray ])
        ~initialization:(close ~expected params.matrices.up : bool)];
  [%expect
    {|
    ((attention
      (At
       ((0 Narrow) (1 Narrow) (2 Narrow) (3 Wide) (5 Narrow) (6 Narrow) (7 Wide))))
     (initialization true))
    |}];
  let params = perturb params in
  let memory =
    Tensor.Typed.F32.init_flat ~dims:[: 2; 6; 16 :] ~f:(fun i ->
      F32.of_f64 (F64.unbox (Float.cos (Float.of_int i))))
    |> Value.of_typed_tensor
  in
  (* Expand the live parameters into the original decoder. Zero rows in the omitted
     projections and biases give identity residuals in blocks 6 and 8. Norms 12 and 15
     belong to those branches. *)
  let run ~expand =
    let config = if expand then full else nine in
    let%fox objective ~(memory : (Value.t[@shape [ 2; 6; 16 ]])) (params : Model.t)
      : (Value.t[@shape []])
      =
      let params =
        if not expand
        then params
        else (
          let restore x =
            Value.scatter_add x ~size:11 ~dim:0 ~indices:(Value.indices slots)
          in
          let { Model.matrices; auxiliary } = params in
          let bias =
            Option.map auxiliary.bias ~f:(fun b ->
              { b with up = restore b.up; down = restore b.down })
          in
          let size = (Value.dims auxiliary.gains).:(0) + 2 in
          let indices =
            Iarray.init size ~f:Fn.id
            |> Iarray.filter ~f:(fun i -> i <> 12 && i <> 15)
            |> Value.indices
          in
          let gains = Value.scatter_add auxiliary.gains ~size ~dim:0 ~indices in
          { Model.matrices =
              { matrices with up = restore matrices.up; down = restore matrices.down }
          ; auxiliary = { auxiliary with bias; gains }
          })
      in
      let ~loss, ~peaks:_ =
        (Model.loss_and_peaks ~config ~first_order:false [@fox])
          ~memory
          params
          ~inputs
          ~targets
      in
      loss
    in
    Fox.jit ~result:`Host (Fox.grad_and_value objective) ~memory params
  in
  let ~value:expected, ~gradient:(~memory:reference_memory, reference) =
    run ~expand:true
  in
  let ~value, ~gradient:(~memory, gradient) = run ~expand:false in
  let leaves model = Model.tree_of_t model |> Value_tree.flatten in
  print_s
    [%message
      ""
        ~loss:(close ~expected value : bool)
        ~parameter_gradients:
          (List.for_all2_exn
             (leaves reference)
             (leaves gradient)
             ~f:(fun expected actual -> close ~expected actual)
           : bool)
        ~memory_gradient:(close ~expected:reference_memory memory : bool)];
  [%expect {| ((loss true) (parameter_gradients true) (memory_gradient true)) |}]
;;

let%expect_test "the seven-attention models have no unused slots" =
  let gradient config =
    let params = Model.create ~copy_head:false ~config ~seed:42 ~bias:true |> perturb in
    let%fox objective (params : Model.t) : (Value.t[@shape []]) =
      (Model.loss ~config [@fox]) params ~inputs ~targets
    in
    Fox.jit ~result:`Host (Fox.grad objective) params
  in
  let summarize name leaf =
    let dims = Value.dims leaf in
    let slots = dims.:(0) in
    let active = Array.create ~len:slots false in
    Value.to_typed_tensor_exn Float32 leaf
    |> Tensor.Typed.iteri ~f:(fun index value ->
      if Float32.is_finite value && Float32.(value <> 0.s)
      then active.(index.:(0)) <- true);
    let receiving_gradients = Array.count active ~f:Fn.id in
    print_s [%message (name : string) (dims : int iarray) (receiving_gradients : int)]
  in
  let full = gradient (Model.Config.seven config) in
  summarize "attention" full.matrices.attention;
  summarize "attention bias" (Option.value_exn full.auxiliary.bias).attention;
  summarize "feed-forward up" full.matrices.up;
  summarize "feed-forward down" full.matrices.down;
  summarize "gains" full.auxiliary.gains;
  [%expect
    {|
    ((name attention) (dims (28 16 16)) (receiving_gradients 28))
    ((name "attention bias") (dims (28 16)) (receiving_gradients 28))
    ((name "feed-forward up") (dims (11 64 16)) (receiving_gradients 11))
    ((name "feed-forward down") (dims (11 16 64)) (receiving_gradients 11))
    ((name gains) (dims (20 16)) (receiving_gradients 20))
    |}];
  let mixed = gradient (Model.Config.mixed config) in
  let narrow = Option.value_exn mixed.matrices.narrow in
  let bias = Option.value_exn mixed.auxiliary.bias in
  let narrow_bias = Option.value_exn bias.narrow in
  summarize "wide attention" mixed.matrices.attention;
  summarize "wide bias" bias.attention;
  summarize "narrow QKV" narrow.qkv;
  summarize "narrow projection" narrow.project;
  summarize "narrow QKV bias" narrow_bias.qkv;
  summarize "narrow projection bias" narrow_bias.project;
  [%expect
    {|
    ((name "wide attention") (dims (8 16 16)) (receiving_gradients 8))
    ((name "wide bias") (dims (8 16)) (receiving_gradients 8))
    ((name "narrow QKV") (dims (15 8 16)) (receiving_gradients 15))
    ((name "narrow projection") (dims (5 16 8)) (receiving_gradients 5))
    ((name "narrow QKV bias") (dims (15 8)) (receiving_gradients 15))
    ((name "narrow projection bias") (dims (5 16)) (receiving_gradients 5))
    |}];
  let compact = Some { Model.Config.positions = [: 1; 3; 5; 6; 7 :]; factor = 2 } in
  let nine = gradient (Model.Config.mixed9 { config with compact }) in
  let narrow = Option.value_exn nine.matrices.narrow in
  summarize "wide attention" nine.matrices.attention;
  summarize "narrow QKV" narrow.qkv;
  summarize "narrow projection" narrow.project;
  summarize "up" nine.matrices.up;
  summarize "down" nine.matrices.down;
  summarize "compact" (Option.value_exn nine.matrices.compact);
  summarize "gains" nine.auxiliary.gains;
  [%expect
    {|
    ((name "wide attention") (dims (8 16 16)) (receiving_gradients 8))
    ((name "narrow QKV") (dims (15 8 16)) (receiving_gradients 15))
    ((name "narrow projection") (dims (5 16 8)) (receiving_gradients 5))
    ((name up) (dims (4 64 16)) (receiving_gradients 4))
    ((name down) (dims (4 16 64)) (receiving_gradients 4))
    ((name compact) (dims (10 32 16)) (receiving_gradients 10))
    ((name gains) (dims (18 16)) (receiving_gradients 18))
    |}]
;;

let%expect_test "zero biases preserve features and all projections learn a bias" =
  let tokens values = Tensor.of_list2_exn Int64 [ values ] |> Value.of_tensor in
  let inputs = tokens [ 1L; 2L; 5L; 2L; 17L; 11L; 24L; 30L ] in
  let targets = tokens [ 2L; 1L; 0L; 3L; 1L; 2L; 0L; 1L ] in
  let params = Model.create ~copy_head:false ~config ~seed:42 ~bias:true in
  let plain = Model.create ~copy_head:false ~config ~seed:42 ~bias:false in
  let features = Fox.jit ~result:`Host (Model.features ~config) in
  let difference =
    let enabled = features params inputs in
    let disabled = features plain inputs in
    eval ~f:(fun () ->
      let delta = Value.sub enabled disabled in
      Value.sum (Value.mul delta delta))
  in
  print_s [%message (difference : Value.t)];
  [%expect {| (difference (Tensor 0 Float32)) |}];
  (* Compared with PyTorch Float32. *)
  let params = perturb params in
  let%fox objective (params : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config [@fox]) params ~inputs ~targets
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) params in
  let { Model.Bias.attention; narrow = _; up; down; head } =
    Option.value_exn gradient.auxiliary.bias
  in
  let norm x =
    eval ~f:(fun () -> Value.maximum x (Value.neg x) |> Value.sum)
    |> Value.to_float_exn
    |> Float.round_decimal ~decimal_digits:5
  in
  let loss = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:5 in
  print_s
    [%message
      (loss : float)
        ~attention:(norm attention : float)
        ~up:(norm up : float)
        ~down:(norm down : float)
        ~head:(norm head : float)];
  [%expect
    {|
    ((loss 3.48398) (attention 0.21924) (up 0.27703) (down 0.14109)
     (head 1.74646))
    |}]
;;

let training_expr config =
  let in_tree_def =
    Model.create ~copy_head:false ~config ~seed:109 ~bias:true
    |> Model.tree_of_t
    |> Value_tree.to_def
  in
  let%fox objective (params : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config [@fox]) params ~inputs ~targets
  in
  build_expr (module Model) (module Model) ~in_tree_def ~f:(fun params ->
    (Fox.grad objective [@fox]) params)
;;

let packed_attention op =
  Option.bind (Op.as_custom op) ~f:(fun (~primitive, ~operands:_) ->
    Fox_nn.For_testing.packed_attention primitive)
;;

let%expect_test "only narrow layers restrict their attention in both passes" =
  let config =
    Model.Config.mixed { config with width = 32; depth = 16; bf16 = true; fused = true }
  in
  let show narrow_window =
    let layers =
      List.filter_map
        (training_expr { config with narrow_window }).equations
        ~f:(fun { var; op } ->
          Option.map (packed_attention op) ~f:(fun (~direction, ~window) ->
            let depth = Iarray.last_exn (Expr.Var.dims var) in
            let direction =
              match direction with
              | `Forward -> "forward"
              | `Backward -> "backward"
            in
            [%sexp (direction : string), (depth : int), (window : int option)]))
    in
    print_s [%sexp (layers : Sexp.t list)]
  in
  show None;
  [%expect
    {|
    ((forward 8 ()) (forward 8 ()) (forward 8 ()) (forward 16 ()) (forward 8 ())
     (forward 8 ()) (forward 16 ()) (backward 16 ()) (backward 8 ())
     (backward 8 ()) (backward 16 ()) (backward 8 ()) (backward 8 ())
     (backward 8 ()))
    |}];
  show (Some 3);
  [%expect
    {|
    ((forward 8 (3)) (forward 8 (3)) (forward 8 (3)) (forward 16 ())
     (forward 8 (3)) (forward 8 (3)) (forward 16 ()) (backward 16 ())
     (backward 8 (3)) (backward 8 (3)) (backward 16 ()) (backward 8 (3))
     (backward 8 (3)) (backward 8 (3)))
    |}]
;;

let%expect_test "a narrow window must be positive and affect at least one layer" =
  let open Expect_test_helpers_core in
  let check (config : Model.Config.t) window =
    require_does_raise (fun () ->
      training_expr { config with narrow_window = Some window })
  in
  check (Model.Config.mixed config) 0;
  [%expect {| (Invalid_argument "Expected a positive narrow attention window") |}];
  check config 3;
  [%expect {| (Invalid_argument "A narrow window requires narrow attention layers") |}]
;;

let%expect_test "round wide and narrow attention projections independently" =
  let show ~qkv ~project =
    let config =
      { Model.Config.tiny with
        bf16 = true
      ; attention_layers = `At [: 0, `Wide; 1, `Narrow :]
      ; fp8_qkv = qkv
      ; fp8_project = project
      }
    in
    (* In forward order each projection rounds its activation and matrix. In reverse order
       only full precision emulation rounds the incoming cotangent as well. *)
    let rounded =
      List.filter_map (training_expr config).equations ~f:(fun { var; op } ->
        match op with
        | Unary (Round_e4m3fn, _) -> Some (Expr.Var.dims var)
        | _ -> None)
    in
    print_s [%sexp (rounded : int iarray list)]
  in
  let full = Model.Config.Round_gradients { scale = 448. } in
  show ~qkv:full ~project:Disabled;
  [%expect {| ((2 6 16) (16 48) (2 6 16) (16 24) (2 6 24) (2 6 48)) |}];
  show ~qkv:Disabled ~project:full;
  [%expect {| ((2 6 16) (16 16) (2 6 8) (8 16) (2 6 16) (2 6 16)) |}];
  show ~qkv:Straight_through ~project:Straight_through;
  [%expect {| ((2 6 16) (16 48) (2 6 16) (16 16) (2 6 16) (16 24) (2 6 8) (8 16)) |}]
;;

let%expect_test "training keeps QKV packed around CUDA attention when the depth permits" =
  let trace ~depth =
    let config =
      { Model.Config.reference with
        width = 2 * depth
      ; depth
      ; vocabulary = 32
      ; layers = 1
      }
    in
    let expr = training_expr config in
    let stage name direction var =
      [%sexp
        (name : string)
        , (direction : [ `Forward | `Tangent | `Backward ])
        , (Expr.Var.shape var : Shape.t)]
    in
    let stages =
      List.filter_map expr.equations ~f:(fun { var; op } ->
        Option.bind (Op.as_custom op) ~f:(fun (~primitive, ~operands:_) ->
          match Fox_nn.For_testing.packed_attention primitive with
          | Some (~direction, ~window:_) ->
            Some
              (stage "Attention" (direction :> [ `Forward | `Tangent | `Backward ]) var)
          | None ->
            Option.map (Fox_nn.For_testing.packed_rotary primitive) ~f:(fun direction ->
              stage "Rotary" direction var)))
    in
    print_s [%sexp (stages : Sexp.t list)]
  in
  trace ~depth:128;
  [%expect
    {|
    ((Rotary Forward ((dims (2 6 3 2 128)) (type_ Bfloat16)))
     (Attention Forward ((dims (2 6 2 128)) (type_ Bfloat16)))
     (Attention Backward ((dims (2 6 3 2 128)) (type_ Bfloat16)))
     (Rotary Backward ((dims (2 6 3 2 128)) (type_ Bfloat16))))
    |}];
  trace ~depth:96;
  [%expect
    {|
    ((Attention Forward ((dims (2 6 2 96)) (type_ Bfloat16)))
     (Attention Backward ((dims (2 6 3 2 96)) (type_ Bfloat16))))
    |}]
;;

let%expect_test "candidate stages include their first update and leave early prefixes \
                 unchanged"
  =
  let module Candidates = Step.Candidate_schedule in
  let stages = List.map [ "1,22"; "4,26"; "7,full" ] ~f:Candidates.stage_of_string in
  let schedule =
    Candidates.create
      ~vocabulary:config.vocabulary
      ~schedule_steps:10
      ~sampled_classes:None
      ~sampled_updates:None
      ~stages
  in
  let show steps =
    let selected = List.map steps ~f:(fun step -> Candidates.classes schedule ~step) in
    print_s [%message (steps : int list) (selected : int option list)]
  in
  show [ 1; 2; 3 ];
  [%expect {| ((steps (1 2 3)) (selected ((22) (22) (22)))) |}];
  show [ 4; 6; 7; 10 ];
  [%expect {| ((steps (4 6 7 10)) (selected ((26) (26) () ()))) |}]
;;

let%expect_test "three horizons taper to ordinary next-token prediction" =
  let show step =
    let weights = Prediction.schedule ~count:1 ~step ~steps:1122 in
    print_s [%sexp (Value.to_tensor_exn weights : Tensor.t)]
  in
  show 1;
  [%expect {| ((1 0.5 0.25)) |}];
  show 321;
  [%expect {| ((1 0.5 0)) |}];
  show 682;
  [%expect {| ((1 0 0)) |}]
;;

let%expect_test "prediction masks respect document starts and sequence ends" =
  let schedule = Value.of_tensor (Tensor.of_list Float32 [ 1.s; 0.5s; 0.25s ]) in
  let show ~inputs ~targets =
    let ids rows = Tensor.of_list2_exn Int64 rows |> Value.of_tensor in
    let ~labels, ~weights =
      eval ~f:(fun () ->
        (Prediction.align [@fox]) ~inputs:(ids inputs) ~targets:(ids targets) ~schedule)
    in
    print_s
      [%message
        ""
          ~labels:(Value.to_tensor_exn labels : Tensor.t)
          ~weights:(Value.to_tensor_exn weights : Tensor.t)]
  in
  (* Token 50256 maps to candidate index 0. Index 0 can also be a valid label. *)
  show
    ~inputs:[ [ 4L; 5L; 50256L; 8L ]; [ 50256L; 6L; 7L; 8L ] ]
    ~targets:[ [ 2L; 0L; 3L; 1L ]; [ 4L; 5L; 3L; 0L ] ];
  [%expect
    {|
    ((labels
      (((2 0 3) (0 3 1) (3 1 0) (1 0 0)) ((4 5 3) (5 3 0) (3 0 0) (0 0 0))))
     (weights
      (((1 0.5 0) (1 0 0) (1 0.5 0) (1 0 0))
       ((1 0.5 0.25) (1 0.5 0.25) (1 0.5 0) (1 0 0)))))
    |}];
  show ~inputs:[ [ 1L ] ] ~targets:[ [ 0L ] ];
  [%expect {| ((labels (((0 0 0)))) (weights (((1 0 0))))) |}]
;;

let%expect_test "narrower MLPs keep each layer’s initialization and projection biases" =
  let create mlp_factor =
    let config = { config with mlp_factor } in
    Model.create ~config ~seed:42 ~copy_head:false ~bias:true
  in
  let full = create 4 in
  let show factor =
    let params = create factor in
    let bias = Option.value_exn params.auxiliary.bias in
    let up = params.matrices.up in
    let prefix =
      eval ~f:(fun () ->
        Value.slice full.matrices.up ~dim:1 ~start:0 ~stop:(factor * config.width))
    in
    print_s
      [%message
        ""
          ~up:(Value.dims up : int iarray)
          ~down:(Value.dims params.matrices.down : int iarray)
          ~bias:(Value.dims bias.up : int iarray)
          ~same_rows:
            (Tensor.allclose (Value.to_tensor_exn prefix) (Value.to_tensor_exn up) : bool)]
  in
  show 2;
  [%expect {| ((up (2 32 16)) (down (2 16 32)) (bias (2 32)) (same_rows true)) |}];
  show 3;
  [%expect {| ((up (2 48 16)) (down (2 16 48)) (bias (2 48)) (same_rows true)) |}]
;;

let%expect_test "compact MLPs match dense MLPs with unused output columns zeroed" =
  let full = { config with layers = 3 } in
  let positions = [: 0; 2 :] in
  let small = { full with compact = Some { positions; factor = 2 } } in
  let create config = Model.create ~copy_head:false ~config ~seed:317 ~bias:false in
  let matrix (p : Model.t) = Option.value_exn p.matrices.compact in
  let slice x ~start ~stop = Value.slice x ~dim:0 ~start ~stop in
  let ~dense, ~compact =
    let dense = create full in
    let compact = create small in
    let down =
      Fox_random.normal ~type_:Float32 ~std:0.02 ~dims:[: 2; 32; 16 :] (Fox_random.key 17)
    in
    eval ~f:(fun () ->
      let up = slice (matrix compact) ~start:0 ~stop:2 in
      let bank = Value.concat [ up; down ] ~dim:0 in
      let compact =
        { compact with matrices = { compact.matrices with compact = Some bank } }
      in
      let unused =
        Value.broadcast (Value.of_float ~type_:Float32 0.) ~dims:(Value.dims down)
      in
      let down =
        Value.concat [ down; unused ] ~dim:1
        |> Value.transpose
        |> Value.scatter_add ~dim:0 ~indices:(Value.indices positions) ~size:3
      in
      let dense = { dense with matrices = { dense.matrices with down } } in
      ~dense, ~compact)
  in
  let run config p =
    let%fox objective (p : Model.t) : (Value.t[@shape []]) =
      (Model.features ~config [@fox]) p inputs |> Value.mean
    in
    Fox.jit ~result:`Host (Fox.grad_and_value objective) p
  in
  let ~value:expected, ~gradient:reference = run full dense in
  let ~value, ~gradient = run small compact in
  let close ~expected x =
    Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn x)
  in
  print_s
    [%message
      ""
        ~compact:(Value.dims (matrix compact) : int iarray)
        ~ordinary:(Value.dims compact.matrices.up : int iarray)
        ~matches:(close ~expected value : bool)];
  [%expect {| ((compact (4 32 16)) (ordinary (1 64 16)) (matches true)) |}];
  let expected =
    eval ~f:(fun () ->
      let select x =
        Value.gather x ~dim:0 ~indices:(Value.indices positions)
        |> Value.slice ~dim:1 ~start:0 ~stop:32
      in
      let up = select reference.matrices.up in
      let down = select (Value.transpose reference.matrices.down) in
      Value.concat [ up; down ] ~dim:0)
  in
  print_s
    [%message
      ""
        ~projected:(close ~expected (matrix gradient) : bool)
        ~embedding:
          (close ~expected:reference.auxiliary.embedding gradient.auxiliary.embedding
           : bool)];
  [%expect {| ((projected true) (embedding true)) |}]
;;

let%expect_test "the signed sum learns before the n-gram projection" =
  let config = { config with ngram_width = Some 7 } in
  let params = Model.create ~config ~copy_head:false ~seed:42 ~bias:false in
  let%fox objective
    ~(params : Model.t)
    ~(memory : (Value.t[@shape [ 2; 6; memory_width ]]))
    : (Value.t[@shape []])
    =
    (Model.features ~config [@fox]) ~memory params inputs |> Value.sum
  in
  let run = Fox.jit ~result:`Host (Fox.grad objective) in
  let show fill =
    let memory =
      Tensor.Typed.F32.create ~dims:[: 2; 6; 7 :] (F32.unbox fill)
      |> Value.of_typed_tensor
    in
    let ~params, ~memory = run ~params ~memory in
    let projection = Option.value_exn params.auxiliary.ngram_projection in
    let norm x =
      eval ~f:(fun () -> Value.maximum x (Value.neg x) |> Value.sum)
      |> Value.to_float_exn
      |> Float.round_significant ~significant_digits:4
    in
    print_s
      [%message
        ""
          ~projection_shape:(Value.dims projection : int iarray)
          ~projection_gradient:(norm projection : float)
          ~memory_gradient:(norm memory : float)]
  in
  (* Initially every sparse row is zero. Its gradient must still reach the table. *)
  show 0.s;
  [%expect
    {| ((projection_shape (16 7)) (projection_gradient 0) (memory_gradient 9.679)) |}];
  show 1.s;
  [%expect
    {|
    ((projection_shape (16 7)) (projection_gradient 127.4)
     (memory_gradient 9.568))
    |}]
;;

let%expect_test "only input IDs update value embeddings and all active planes get \
                 gradients"
  =
  let measure (config : Model.Config.t) =
    let config = { config with value_embeddings = true } in
    let params = Model.create ~copy_head:false ~config ~seed:42 ~bias:true |> perturb in
    let%fox objective (params : Model.t) : (Value.t[@shape []]) =
      (Model.loss ~config [@fox]) params ~inputs ~targets
    in
    let grad = Fox.jit ~result:`Host (Fox.grad objective) params in
    let features = Option.value_exn grad.auxiliary.token_values in
    let width = (Value.dims features).:(1) in
    let ids = Array.create ~len:config.vocabulary false in
    let columns = Array.create ~len:width false in
    Value.to_typed_tensor_exn Float32 features
    |> Tensor.Typed.iteri ~f:(fun index value ->
      if Float32.is_finite value && Float32.(value <> 0.s)
      then (
        ids.(index.:(0)) <- true;
        columns.(index.:(1)) <- true));
    let active_ids =
      Array.filter_mapi ids ~f:(fun id active -> Option.some_if active id)
    in
    let active_columns = Array.count columns ~f:Fn.id in
    print_s [%message (width : int) (active_ids : int array) (active_columns : int)]
  in
  measure (Model.Config.mixed config);
  [%expect {| ((width 40) (active_ids (0 1 2 4 5 7 9 10 13)) (active_columns 40)) |}];
  measure (Model.Config.mixed9 config);
  [%expect {| ((width 40) (active_ids (0 1 2 4 5 7 9 10 13)) (active_columns 40)) |}]
;;
