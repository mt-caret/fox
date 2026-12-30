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
  show { params with auxiliary = { params.auxiliary with gains } };
  [%expect
    {|
    ((loss 3.70143) (attention 0.8524) (up 1.1649) (down 1.0207)
     (embedding 1.5527) (head 1.2933) (gains 0.3433))
    |}]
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
    let in_tree_def =
      Model.create ~config ~seed:109 ~bias:true |> Model.tree_of_t |> Value_tree.to_def
    in
    let%fox objective (params : Model.t) : (Value.t[@shape []]) =
      (Model.loss ~config [@fox]) params ~inputs ~targets
    in
    let expr =
      build_expr (module Model) (module Model) ~in_tree_def ~f:(fun params ->
        (Fox.grad objective [@fox]) params)
    in
    let stage name pass var =
      let direction =
        match pass with
        | `Forward -> `Forward
        | `Tangent _ -> `Tangent
        | `Backward _ -> `Backward
      in
      [%sexp
        (name : string)
        , (direction : [ `Forward | `Tangent | `Backward ])
        , (Expr.Var.shape var : Shape.t)]
    in
    let stages =
      List.filter_map expr.equations ~f:(fun { var; op } ->
        match op with
        | Fused_qkv { qkv = _; cos = _; sin = _; eps = _; query_scale = _; pass } ->
          Some (stage "Rotary" pass var)
        | Fused_attention { qkv = _; seed = _; rate = _; pass } ->
          Some (stage "Attention" pass var)
        | _ -> None)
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
