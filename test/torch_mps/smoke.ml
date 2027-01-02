open! Core
open! Ox
open! Fox_core
module Pytorch = Fox_torch.Pytorch

let%fox loss (x : (Value.t[@shape [ n; 2 ]])) : (Value.t[@shape []]) =
  let ids = Value.indices [: 0; 1; 0 :] in
  let z = Value.matmul x (Value.transpose x) in
  Value.gather z ~dim:0 ~indices:ids |> Value.sum
;;

let%fox local_row (x : (Value.t[@shape [ n; width ]]))
  : index:(Value.t[@shape []]) * row:(Value.t[@shape [ width ]])
  =
  let index = Fox.Parallel.axis_index () in
  ~index, ~row:(Value.gather x ~dim:0 ~indices:index)
;;

let%fox bf16_matmul (a : (Value.t[@shape [ m; k ]])) (b : (Value.t[@shape [ k; n ]]))
  : (Value.t[@shape [ m; n ]])
  =
  Value.matmul (Value.cast a Bfloat16) (Value.cast b Bfloat16)
  |> fun y -> Value.cast y Float32
;;

let%fox cast_to_int64 (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
  Value.cast x Int64
;;

let%fox dropout_mask (key : (Value.t[@shape []])) : (Value.t[@shape [ 2; 4; 8 ]]) =
  (Fox_random.dropout_mask_from_key ~rate:0.1 ~dims:[: 2; 4; 8 :] [@fox]) key
;;

let check ~label ?(tol = 1e-4) ~expected actual =
  let actual = Value.to_tensor_exn actual in
  let expected = Value.to_tensor_exn expected in
  let actual_f = Tensor.to_typed_exn Float32 actual in
  let expected_f = Tensor.to_typed_exn Float32 expected in
  let max_diff = ref 0. in
  Tensor.Typed.iteri expected_f ~f:(fun idx e ->
    let a = Tensor.Typed.get actual_f idx in
    let d = Float.abs (Float32.to_float a -. Float32.to_float e) in
    if Float.(d > !max_diff) then max_diff := d);
  if Float.(!max_diff > tol) || not (Float.is_finite !max_diff)
  then
    raise_s
      [%message
        "MPS mismatch"
          (label : string)
          (max_diff : float ref)
          (actual : Tensor.t)
          (expected : Tensor.t)]
;;

let check_exact ~label ~expected actual =
  let actual = Value.to_tensor_exn actual in
  let expected = Value.to_tensor_exn expected in
  if not (Tensor.allclose actual expected)
  then
    raise_s
      [%message
        "MPS exact mismatch" (label : string) (actual : Tensor.t) (expected : Tensor.t)]
;;

let () =
  let available = Torch.Mps.is_available () in
  print_s [%message (available : bool)];
  if not available then failwith "Torch MPS is not available";
  let device = Torch.Device.Mps in
  let x =
    Tensor.of_list2_exn Float32 [ [ 1.0s; 2.0s ]; [ 3.0s; 4.0s ] ] |> Value.of_tensor
  in
  let run x = (Fox.grad_and_value loss [@fox]) x in
  let ~value:reference, ~gradient:expected = eval ~f:(fun () -> run x) in
  let x_dev = Pytorch.device_put ~device x in
  let ~value, ~gradient = Pytorch.handle_on_device ~device ~f:(fun () -> run x_dev) in
  let ~index, ~row =
    Pytorch.handle_on_device ~device ~f:(fun () -> (local_row [@fox]) x_dev)
  in
  Torch.Mps.synchronize ();
  List.iter [ x_dev; value; gradient; index; row ] ~f:(fun v ->
    match Pytorch.device v with
    | Some actual when Torch.Device.equal device actual -> ()
    | actual -> raise_s [%message "Unexpected placement" (actual : Torch.Device.t option)]);
  check ~label:"loss" ~expected:reference value;
  check ~label:"grad" ~expected gradient;
  print_s
    [%message "basic" (device : Torch.Device.t) (value : Value.t) (gradient : Value.t)];
  (* Test BF16 matmul *)
  let a =
    Tensor.init Float32 ~dims:[: 8; 16 :] ~f:(fun i ->
      Float32.of_float (Float.of_int ((i.:(0) * 16) + i.:(1)) *. 0.01))
    |> Value.of_tensor
  in
  let b =
    Tensor.init Float32 ~dims:[: 16; 8 :] ~f:(fun i ->
      Float32.of_float (Float.of_int ((i.:(0) * 8) + i.:(1)) *. 0.01))
    |> Value.of_tensor
  in
  let expected_bf16 = eval ~f:(fun () -> (bf16_matmul [@fox]) a b) in
  let actual_bf16 =
    Pytorch.handle_on_device ~device ~f:(fun () ->
      (bf16_matmul [@fox]) (Pytorch.device_put ~device a) (Pytorch.device_put ~device b))
  in
  Torch.Mps.synchronize ();
  check ~label:"bf16_matmul" ~tol:1e-2 ~expected:expected_bf16 actual_bf16;
  print_endline "bf16_matmul ok";
  (* Test SplitMix64 dropout mask on MPS *)
  let key = Fox_random.key 42 |> Fox_random.device_key in
  let expected_mask = eval ~f:(fun () -> (dropout_mask [@fox]) key) in
  let actual_mask =
    Pytorch.handle_on_device ~device ~f:(fun () ->
      (dropout_mask [@fox]) (Pytorch.device_put ~device key))
  in
  Torch.Mps.synchronize ();
  check_exact ~label:"dropout_mask" ~expected:expected_mask actual_mask;
  print_endline "dropout_mask ok";
  (* Test Cast Float32 and Bfloat16 -> Int64 on MPS *)
  let floats =
    Tensor.of_list Float32 [ -2.5s; 0.0s; 3.7s; Float32.nan ] |> Value.of_tensor
  in
  let bf16s = eval ~f:(fun () -> Value.cast floats Bfloat16) in
  List.iter
    [ "f32", floats; "bf16", bf16s ]
    ~f:(fun (label, input) ->
      let expected_i64 = eval ~f:(fun () -> (cast_to_int64 [@fox]) input) in
      let actual_i64 =
        Pytorch.handle_on_device ~device ~f:(fun () ->
          (cast_to_int64 [@fox]) (Pytorch.device_put ~device input))
      in
      Torch.Mps.synchronize ();
      check_exact ~label:("cast_to_int64_" ^ label) ~expected:expected_i64 actual_i64);
  print_endline "cast_to_int64 ok"
;;
