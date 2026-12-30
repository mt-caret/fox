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

let%expect_test "the zero classifier starts uniform, then gradients reach all six banks" =
  let run = Fox.jit ~result:`Host (Fox.grad_and_value loss) in
  let show p =
    let ~value, ~gradient = run p in
    let norm x =
      eval ~f:(fun () -> Value.mul x x |> Value.sum |> Value.sqrt)
      |> Value.to_float_exn
      |> Float.round_decimal ~decimal_digits:4
    in
    let { Model.matrices = { attention; up; down }
        ; auxiliary = { embedding; head; gains; bias = _ }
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
  let init = Model.create ~config ~seed:109 ~bias:false in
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

let%expect_test "zero biases preserve features and all projections learn a bias" =
  let tokens values = Tensor.of_list2_exn Int64 [ values ] |> Value.of_tensor in
  let inputs = tokens [ 1L; 2L; 5L; 2L; 17L; 11L; 24L; 30L ] in
  let targets = tokens [ 2L; 1L; 0L; 3L; 1L; 2L; 0L; 1L ] in
  let params = Model.create ~config ~seed:42 ~bias:true in
  let plain = Model.create ~config ~seed:42 ~bias:false in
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
  (* Give every weight and bias a deterministic nonzero perturbation so the backward pass
     reaches all the projections. Compared with PyTorch Float32. *)
  let params =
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
  in
  let%fox objective (params : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config [@fox]) params ~inputs ~targets
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) params in
  let { Model.Bias.attention; up; down; head } =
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
