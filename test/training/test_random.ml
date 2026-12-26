open! Core
open! Fox_core

let%test_unit "random keys are reproducible across branching and restarting" =
  let sample k =
    Fox_random.xavier_normal ~type_:Float32 ~fan_in:4 ~fan_out:8 k |> Value.to_tensor_exn
  in
  let key = Fox_random.key 42 in
  let left, right = Fox_random.split key in
  let a = sample left in
  let b = sample right in
  assert (not (Tensor.allclose a b));
  assert (Tensor.allclose a (sample (fst (Fox_random.split key))));
  assert (Tensor.allclose b (sample right));
  let step n = Fox_random.fold_in key n |> sample in
  assert (not (Tensor.allclose (step 41) (step 42)));
  assert (Tensor.allclose (step 42) (sample (Fox_random.fold_in (Fox_random.key 42) 42)))
;;

let%test_unit "changing a dropout mask changes the gradient without retracing" =
  let dims = [: 64 :] in
  let traces = ref 0 in
  let rate = 0.5 in
  let run =
    Fox_jit.jit
      (module Value.Tuple2)
      (module Value.Tuple2)
      ~result:`Host
      ~f:(fun (x, mask) ->
        Int.incr traces;
        let f x = Fox_random.dropout ~rate ~mask x in
        f x, grad' ~x ~f:(fun x -> f x |> Value.sum))
      ()
    |> Staged.unstage
  in
  let ones = Tensor.Typed.ones ~dims |> Value.of_typed_tensor in
  let test key =
    let mask = Fox_random.dropout_mask ~dims ~rate key in
    let out, grad = run (ones, mask) in
    let expected =
      let mask = Value.to_typed_tensor_exn Bool mask in
      Tensor.Typed.map Float mask ~f:(function
        | true -> 2.
        | false -> 0.)
      |> Tensor.of_typed
    in
    assert (Tensor.allclose expected (Value.to_tensor_exn out));
    assert (Tensor.allclose expected (Value.to_tensor_exn grad));
    expected
  in
  let a, b = Fox_random.split (Fox_random.key 1) in
  assert (not (Tensor.allclose (test a) (test b)));
  [%test_eq: int] !traces 1;
  List.iter [ -1.; 1.; Float.nan ] ~f:(fun rate ->
    assert (Exn.does_raise (fun () -> Fox_random.dropout_mask ~dims ~rate a)))
;;
