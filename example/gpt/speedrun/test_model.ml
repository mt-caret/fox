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
  let params = Model.create ~config ~seed:42 ~bias:true in
  let classes = Tensor.indices [: 5; 0; 3; 2 :] |> Value.of_tensor in
  let targets = tokens [: 0; 0; 2; 1; 0; 0; 1; 0; 2; 2; 0; 1 :] in
  let%fox objective (params : Model.t) : (Value.t[@shape []]) =
    (Model.loss ~config [@fox]) ~classes params ~inputs ~targets
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) params in
  let loss = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:5 in
  print_s [%message (loss : float)];
  [%expect {| (loss 1.38629) |}];
  let { Model.Bias.head; attention = _; up = _; down = _ } =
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
