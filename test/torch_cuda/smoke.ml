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

(* There is no operand from which the implementation could infer the target device. *)
let constant =
  Primitive.declare
    ~name:"constant"
    (module Unit)
    ~infer:(fun () -> function
      | [::] -> Ok { Shape.dims = [::]; type_ = T Float }
      | _ -> Or_error.error_string "Expected no operands")
    [: Implements
         ( Pytorch.Primitive.backend
         , fun () ~device _ ->
             Torch.Tensor.of_double0 3. |> Torch.Tensor.to_device ~device )
    :]
;;

let () =
  let device = Torch.Device.Cuda 0 in
  let x =
    Tensor.of_list2_exn Float32 [ [ 1.0s; 2.0s ]; [ 3.0s; 4.0s ] ] |> Value.of_tensor
  in
  let run x = (Fox.grad_and_value loss [@fox]) x in
  let ~value:reference, ~gradient:expected = eval ~f:(fun () -> run x) in
  let x = Pytorch.device_put ~device x in
  let ~value, ~gradient = Pytorch.handle_on_device ~device ~f:(fun () -> run x) in
  let ~index, ~row =
    Pytorch.handle_on_device ~device ~f:(fun () -> (local_row [@fox]) x)
  in
  let literal =
    Pytorch.handle_on_device ~device ~f:(fun () ->
      Primitive.call constant ~static:() ~operands:[::])
  in
  List.iter [ x; value; gradient; index; row; literal ] ~f:(fun v ->
    match Pytorch.device v with
    | Some actual when Torch.Device.equal device actual -> ()
    | actual -> raise_s [%message "Unexpected placement" (actual : Torch.Device.t option)]);
  let check ~expected actual =
    let actual = Value.to_tensor_exn actual in
    let expected = Value.to_tensor_exn expected in
    if not (Tensor.allclose actual expected)
    then raise_s [%message "CUDA mismatch" (actual : Tensor.t) (expected : Tensor.t)]
  in
  check ~expected:reference value;
  check ~expected gradient;
  print_s [%message (device : Torch.Device.t) (value : Value.t) (gradient : Value.t)];
  print_s [%message (index : Value.t) (row : Value.t) (literal : Value.t)]
;;
