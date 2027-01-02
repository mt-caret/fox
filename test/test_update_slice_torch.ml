open! Core
open! Fox_core
open! Ox
module Torch = Fox_torch.Pytorch

let%expect_test "Torch uses both endpoints and clamps unchecked starts before writing" =
  let base = Tensor.of_list Float [ 1.; 2.; 3.; 4. ] in
  let update = Tensor.of_list Float [ 7.; 8. ] in
  let show start =
    let start = Value.to_tensor_exn (Value.of_i64 start) in
    let op = Op.Update_slice { base; dim = 0; start; update } in
    let result =
      Op.map op ~f:Torch.of_tensor |> Torch.For_testing.eval_unchecked |> Torch.to_tensor
    in
    print_s [%sexp (result : Tensor.t)]
  in
  show #0L;
  [%expect {| (7 8 3 4) |}];
  show #1L;
  [%expect {| (1 7 8 4) |}];
  show #2L;
  [%expect {| (1 2 7 8) |}];
  show I64.max_value;
  [%expect {| (1 2 7 8) |}];
  show I64.min_value;
  [%expect {| (7 8 3 4) |}]
;;

let%expect_test "Torch updates a Boolean input from a comparison" =
  let flags = Value.of_tensor (Tensor.of_list Bool [ true; true; false ]) in
  let torch =
    let int64 ids = Torch.of_tensor (Tensor.indices ids) in
    let start = Value.of_i64 #1L |> Value.to_tensor_exn |> Torch.of_tensor in
    let update = Torch.Backend.gt (int64 [: 0; 2 :]) (int64 [: 1; 1 :]) in
    Torch.Backend.update_slice
      (Torch.of_tensor (Value.to_tensor_exn flags))
      ~dim:0
      ~start
      ~update
    |> Torch.to_tensor
  in
  print_s [%sexp (torch : Tensor.t)];
  [%expect {| (true false true) |}]
;;
