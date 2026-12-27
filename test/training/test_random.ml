open! Core
open! Fox_core
open! Expect_test_helpers_core

let%test_unit "20% dropout keeps about 80% of activations and scales them by 1.25" =
  let dims = [: 100; 100 :] in
  let rate = 0.2 in
  let mask = Fox_random.dropout_mask ~rate ~dims (Fox_random.key 1) in
  let ones = Tensor.Typed.ones ~dims |> Value.of_typed_tensor in
  let output =
    eval ~f:(fun () -> (Fox_random.dropout ~rate [@fox]) ~mask ones)
    |> Value.to_typed_tensor_exn Float
  in
  let mask = Value.to_typed_tensor_exn Bool mask in
  let kept = ref 0 in
  Tensor.Typed.iteri mask ~f:(fun i keep ->
    if keep then Int.incr kept;
    [%test_eq: float] (Tensor.Typed.get output i) (if keep then 1.25 else 0.));
  (* The standard deviation of the count is 40 for 10,000 independent draws. *)
  [%test_pred: int] (Int.between ~low:7700 ~high:8300) !kept
;;

let%expect_test "Xavier uses both widths for the variance and preserves their order" =
  let weight = Fox_random.xavier_normal ~fan_in:150 ~fan_out:50 (Fox_random.key 2) in
  print_s [%sexp (Value.dims weight : int iarray)];
  [%expect {| (150 50) |}];
  let variance = eval ~f:(fun () -> Value.var weight) |> Value.to_float_exn in
  (* 2 / (150 + 50) = 0.01. The standard error over 7,500 draws is about 0.00016. *)
  require (Float.between ~low:0.009 ~high:0.011 variance)
;;

let%test_unit "random keys are reproducible across branching and restarting" =
  let sample k =
    Fox_random.xavier_normal ~type_:Float32 ~fan_in:4 ~fan_out:8 k |> Value.to_tensor_exn
  in
  let key = Fox_random.key 42 in
  let ~left, ~right = Fox_random.split key in
  let a = sample left in
  let b = sample right in
  assert (not (Tensor.allclose a b));
  let ~left:again, ~right:_ = Fox_random.split key in
  assert (Tensor.allclose a (sample again));
  assert (Tensor.allclose b (sample right));
  let step n = Fox_random.fold_in key n |> sample in
  assert (Tensor.allclose a (step 0));
  assert (not (Tensor.allclose (step 41) (step 42)));
  assert (Tensor.allclose (step 42) (sample (Fox_random.fold_in (Fox_random.key 42) 42)))
;;

let%expect_test "changing a dropout mask changes the gradient without retracing" =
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
        let f x = (Fox_random.dropout ~rate [@fox]) ~mask x in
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
    require (Tensor.allclose expected (Value.to_tensor_exn out));
    require (Tensor.allclose expected (Value.to_tensor_exn grad));
    expected
  in
  let ~left:a, ~right:b = Fox_random.split (Fox_random.key 1) in
  let different_masks = not (Tensor.allclose (test a) (test b)) in
  print_s [%message (different_masks : bool) ~traces:(!traces : int)];
  [%expect {|
    ((different_masks true)
     (traces          1))
    |}];
  List.iter [ -1.; 1.; Float.nan ] ~f:(fun rate ->
    require_does_raise (fun () -> Fox_random.dropout_mask ~dims ~rate a);
    [%expect {| (Invalid_argument "Fox_random: dropout rate must be in [0, 1)") |}])
;;

let%expect_test "normal parameters and zero-rate Float32 dropout" =
  let key = Fox_random.key 0 in
  let dims = [: 4 :] in
  let sample ~mean = Fox_random.normal ~type_:Float32 ~dims ~std:0. ~mean key in
  require_does_raise (fun () -> sample ~mean:Float.nan);
  [%expect {| (Invalid_argument "Fox_random.normal: mean must be finite") |}];
  require_does_raise (fun () -> Fox_random.xavier_normal ~fan_in:0 ~fan_out:4 key);
  [%expect {| (Invalid_argument "Fox_random.xavier_normal: expected positive widths") |}];
  let x = sample ~mean:2. in
  let mask = Fox_random.dropout_mask ~rate:0. ~dims key in
  let run = Fox.jit ~result:`Host (Fox_random.dropout ~rate:0.) in
  let y = run ~mask x in
  let mean = eval ~f:(fun () -> Value.mean y) |> Value.to_float_exn in
  print_s [%message (mean : float) (y : Value.t)];
  [%expect {| ((mean 2) (y (Tensor (2 2 2 2) (dims (4)) (type_ Float32)))) |}]
;;
