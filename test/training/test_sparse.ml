open! Core
open! Fox_core
module Sparse = Fox_loss.Sparse

let logits =
  Value.of_tensor
    (Tensor.of_list2_exn Float [ [ 1000.; 1000. ]; [ 0.; -1000. ]; [ 4.; 1. ] ])
;;

let%test_unit "sparse cross-entropy and its gradient match dense masked targets" =
  let dense =
    Value.of_tensor (Tensor.of_list2_exn Float [ [ 0.; 1. ]; [ 1.; 0. ]; [ 0.; 0. ] ])
  in
  let targets = Value.indices [: 1; 0; -1 :] in
  let f (x, targets) =
    grad_and_value' ~f:(Sparse.cross_entropy ~ignore_index:(-1) ~targets) ~x
  in
  let compiled =
    Fox_jit.jit (module Value.Tuple2) (module Value.Tuple2) ~f ~result:`Host ()
    |> Staged.unstage
  in
  let expected, grad =
    eval ~f:(fun () ->
      grad_and_value' ~x:logits ~f:(Fox_loss.cross_entropy ~targets:dense))
  in
  List.iter
    [ eval ~f:(fun () -> f (logits, targets)); compiled (logits, targets) ]
    ~f:(fun (loss, gradient) ->
      assert (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn loss));
      assert (Tensor.allclose (Value.to_tensor_exn grad) (Value.to_tensor_exn gradient)));
  let zero, gradient = compiled (logits, Value.indices [: -1; -1; -1 :]) in
  [%test_eq: float] (Value.to_float_exn zero) 0.;
  assert (Tensor.allclose (Value.to_tensor_exn gradient) (Tensor.zeros ~dims:[: 3; 2 :]));
  assert (Exn.does_raise (fun () -> compiled (logits, Value.indices [: 1; 2; 0 :])))
;;

let%test_unit "accuracy stays on device and breaks ties by the lowest class ID" =
  let f (x, targets) = Sparse.accuracy ~ignore_index:(-1) ~targets x in
  let run = Fox_jit.jit (module Value.Tuple2) (module Value) ~f () |> Staged.unstage in
  let result = run (logits, Value.indices [: 0; 1; -1 :]) in
  assert (Fox_jit.is_device result);
  [%test_eq: float] (Value.to_float_exn result) 0.5;
  Fox_jit.release result
;;
