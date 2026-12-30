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
    let { Model.matrices = { attention; narrow = _; up; down }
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

let%expect_test "an eleven-block model with seven attention sublayers has no unused slots"
  =
  let gradient config =
    let params = Model.create ~config ~seed:42 ~bias:true |> perturb in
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
