open! Core
open! Expect_test_helpers_core
open! Fox_core
module Pytorch = Fox_torch.Pytorch

let%expect_test "int64 storage and Torch round trips preserve all bits" =
  let round_trip tensor =
    let actual =
      Value.of_tensor tensor
      |> Value.to_tensor_exn
      |> Pytorch.of_tensor
      |> Pytorch.to_tensor
    in
    [%test_eq: Shape.t] (Tensor.shape tensor) (Tensor.shape actual);
    assert (Tensor.allclose tensor actual);
    print_s [%sexp (actual : Tensor.t)]
  in
  let t = Tensor.Typed.create Int64 ~dims:[: 2; 2 :] Int64.min_value in
  Tensor.Typed.set t [: 0; 1 :] Int64.max_value;
  (* Two consecutive integers that map to the same float64. *)
  Tensor.Typed.set t [: 1; 0 :] 9_007_199_254_740_992L;
  Tensor.Typed.set t [: 1; 1 :] 9_007_199_254_740_993L;
  let tensor = Tensor.of_typed t in
  round_trip tensor;
  [%expect
    {|
    ((-9223372036854775808 9223372036854775807)
     (9007199254740992     9007199254740993))
    |}];
  let scalar i = Tensor.of_lit Int64 (Tensor.get_exn Int64 tensor [: 1; i :]) in
  round_trip (scalar 1);
  [%expect {| 9007199254740993 |}];
  round_trip (Tensor.indices [::]);
  assert (not (Tensor.allclose (scalar 0) (scalar 1)));
  [%expect {| ((dims (0))) |}]
;;

let check f =
  let eager = eval ~f |> Value.to_tensor_exn in
  let torch = Pytorch.handle ~f |> Value.to_tensor_exn in
  if not (Tensor.allclose eager torch)
  then raise_s [%message (eager : Tensor.With_shape.t) (torch : Tensor.With_shape.t)];
  print_s [%sexp (eager : Tensor.t)]
;;

let%expect_test "structural ops on int64 tensors and runtime indexing" =
  let table =
    Tensor.of_list2_exn Int64 [ [ 10L; 20L; 30L ]; [ -1L; -2L; -3L ] ] |> Value.of_tensor
  in
  let indices = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 1L; 0L ]; [ 1L; 1L ] ]) in
  let scalar = Value.of_tensor (Tensor.of_lit Int64 1L) in
  check (fun () -> Value.gather table ~dim:1 ~indices);
  [%expect {|
    (((20 10) (20 20))
     ((-2 -1) (-2 -2)))
    |}];
  check (fun () -> Value.gather table ~dim:1 ~indices:scalar);
  [%expect {| (20 -2) |}];
  check (fun () ->
    let empty = Value.indices [::] |> Value.reshape ~dims:[: 2; 0 :] in
    Value.gather table ~dim:1 ~indices:empty);
  [%expect {| ((dims (2 2 0))) |}];
  check (fun () ->
    let mask = Value.of_tensor (Tensor.of_list Bool [ true; false ]) in
    let row =
      Value.select
        ~mask
        ~on_true:(Value.indices [: 1; 0 :])
        ~on_false:(Value.indices [: 0; 2 :])
    in
    let col = Value.broadcast scalar ~dims:[: 2 :] in
    Value.concat [ row; col ] ~dim:0
    |> Value.slice ~dim:0 ~start:1 ~stop:4
    |> Value.reshape ~dims:[: 3; 1 :]
    |> Value.permute ~axes:[: 1; 0 :]);
  [%expect {| ((2 1 1)) |}];
  check (fun () ->
    let updates =
      Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] |> Value.of_tensor
    in
    Value.scatter_add updates ~dim:(-1) ~indices ~size:3);
  [%expect {| (2 8 0) |}];
  check (fun () -> Value.scatter_add (Value.of_float 2.) ~dim:0 ~indices:scalar ~size:3);
  [%expect {| (0 2 0) |}]
;;

let%expect_test "empty index tensors can gather from and scatter into an empty axis" =
  let indices =
    Tensor.indices [::] |> Tensor.reshape ~dims:[: 0; 2 :] |> Value.of_tensor
  in
  let table = Tensor.zeros ~dims:[: 2; 0 :] |> Value.of_tensor in
  let updates = Tensor.zeros ~dims:[: 2; 0; 2 :] |> Value.of_tensor in
  check (fun () -> Value.gather table ~indices ~dim:1);
  [%expect {| ((dims (2 0 2))) |}];
  check (fun () -> Value.scatter_add updates ~indices ~dim:1 ~size:0);
  [%expect {| ((dims (2 0))) |}];
  check (fun () -> Value.scatter_add updates ~indices ~dim:1 ~size:3);
  [%expect {|
    ((0 0 0)
     (0 0 0))
    |}]
;;

let%expect_test "bounds checks precede narrowing even when a different axis is empty" =
  let data = Tensor.zeros ~dims:[: 0; 3 :] |> Value.of_tensor in
  let check i =
    let indices = Tensor.of_lit Int64 i |> Value.of_tensor in
    let f () = Value.gather data ~dim:1 ~indices in
    require_does_raise (fun () -> eval ~f);
    require_does_raise (fun () -> Pytorch.handle ~f)
  in
  check (-1L);
  [%expect
    {|
    (Invalid_argument "index -1 out of bounds for size 3")
    (Invalid_argument "index -1 out of bounds for size 3")
    |}];
  check 3L;
  [%expect
    {|
    (Invalid_argument "index 3 out of bounds for size 3")
    (Invalid_argument "index 3 out of bounds for size 3")
    |}];
  check Int64.min_value;
  [%expect
    {|
    (Invalid_argument "index -9223372036854775808 out of bounds for size 3")
    (Invalid_argument "index -9223372036854775808 out of bounds for size 3")
    |}];
  check Int64.max_value;
  [%expect
    {|
    (Invalid_argument "index 9223372036854775807 out of bounds for size 3")
    (Invalid_argument "index 9223372036854775807 out of bounds for size 3")
    |}]
;;
