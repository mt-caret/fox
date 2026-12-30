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
        ; auxiliary = { embedding; head; gains }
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
  let init = Model.create ~config ~seed:109 in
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
