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

let%expect_test "keyed normals repeat by key, with the requested scale" =
  let dims = [: 256; 256 :] in
  let draw = Fox_random.normal_from_key ~std:0.25 ~dims in
  let run = Fox.jit ~result:`Host draw in
  let key n = Fox_random.device_key (Fox_random.key n) in
  let sample = run (key 7) in
  let matches other =
    Tensor.allclose (Value.to_tensor_exn sample) (Value.to_tensor_exn other)
  in
  let same = matches (run (key 7)) in
  let changed = not (matches (run (key 8))) in
  let eager = matches (eval ~f:(fun () -> (draw [@fox]) (key 7))) in
  print_s [%message (same : bool) (changed : bool) (eager : bool)];
  [%expect {|
    ((same    true)
     (changed true)
     (eager   true))
    |}];
  let moment f =
    eval ~f:(fun () -> f sample)
    |> Value.to_float_exn
    |> Float.round_decimal ~decimal_digits:3
  in
  let mean = moment (fun x -> Value.mean x) in
  let std = moment (fun x -> Value.sqrt (Value.var x)) in
  print_s [%message (mean : float) (std : float)];
  [%expect {|
    ((mean 0)
     (std  0.25))
    |}]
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

let%expect_test "SplitMix64 stream from seed zero fills rows consecutively" =
  let key = Value.of_i64 #0L in
  let f = Value.random_bits ~dims:[: 2; 2 :] in
  let run = Staged.unstage (Fox_jit.jit' ~f ~result:`Host ()) in
  let bits = run key |> Value.to_tensor_exn in
  require (Tensor.allclose bits (Value.to_tensor_exn (eval ~f:(fun () -> f key))));
  let hex = sprintf "%016Lx" in
  Tensor.Typed.iteri (Tensor.to_typed_exn Int64 bits) ~f:(fun index word ->
    print_s [%sexp ((index, hex word) : int iarray * string)]);
  [%expect
    {|
    ((0 0) e220a8397b1dcdaf)
    ((0 1) 6e789e6aa1b965f4)
    ((1 0) 06c45d188009454f)
    ((1 1) f88bb8a8724c81ec)
    |}];
  let split = Fox.jit ~result:`Host Fox_random.split_device_key in
  let ~left, ~right = split key in
  let word value = Value.to_tensor_exn value |> Tensor.item_exn Int64 in
  print_s
    [%message "" ~left:(hex (word left) : string) ~right:(hex (word right) : string)];
  [%expect {|
    ((left  e220a8397b1dcdaf)
     (right 6e789e6aa1b965f4))
    |}];
  require_does_raise (fun () -> split (Value.of_float 0.));
  [%expect {| "random_bits: expected a scalar Int64 key" |}]
;;

let%expect_test "a scalar dropout key determines the mask and gradient without retracing" =
  let dims = [: 2; 16; 128 :] in
  let rate = 0.5 in
  let traces = ref 0 in
  let transfers = Fox_jit.Transfers.create () in
  let%fox step ~(key : (Value.t[@shape []])) (x : (Value.t[@shape [ 2; 16; 128 ]]))
    : mask:(Value.t[@shape [ 2; 16; 128 ]]) * gradient:(Value.t[@shape [ 2; 16; 128 ]])
    =
    Int.incr traces;
    let mask = (Fox_random.dropout_mask_from_key ~rate ~dims [@fox]) key in
    let gradient =
      grad' ~x ~f:(fun x -> (Fox_random.dropout ~rate [@fox]) ~mask x |> Value.sum)
    in
    ~mask, ~gradient
  in
  let run = Fox.jit ~transfers ~result:`Host step in
  let ones = Tensor.Typed.ones ~dims |> Value.of_typed_tensor in
  let check step =
    let key = Fox_random.fold_in (Fox_random.key 42) step |> Fox_random.device_key in
    let ~mask, ~gradient = run ~key ones in
    let expected =
      eval ~f:(fun () -> (Fox_random.dropout_mask_from_key ~rate ~dims [@fox]) key)
      |> Value.to_typed_tensor_exn Bool
    in
    assert (Tensor.allclose (Tensor.of_typed expected) (Value.to_tensor_exn mask));
    let kept = ref 0 in
    Tensor.Typed.iteri expected ~f:(fun i keep ->
      if keep then Int.incr kept;
      [%test_eq: float]
        (Tensor.get_exn Float (Value.to_tensor_exn gradient) i)
        (if keep then 2. else 0.));
    assert (Int.between !kept ~low:1800 ~high:2300);
    Value.to_tensor_exn mask
  in
  let first = check 41 in
  assert (not (Tensor.allclose first (check 42)));
  assert (Tensor.allclose first (check 41));
  let uploaded_elements = Fox_jit.Transfers.uploaded_elements transfers in
  print_s [%message "" ~traces:(!traces : int) (uploaded_elements : int)];
  [%expect {|
    ((traces            1)
     (uploaded_elements 12291))
    |}]
;;

let%test_unit "zero dropout keeps even scalar activations and accepts empty batches" =
  List.iter
    [ [::]; [: 2; 0; 3 :]; [: 16 :] ]
    ~f:(fun dims ->
      let run = Fox.jit ~result:`Host (Fox_random.dropout_mask_from_key ~rate:0. ~dims) in
      let mask = run (Value.of_i64 #0L) |> Value.to_tensor_exn in
      assert (Tensor.allclose mask (Tensor.Typed.create Bool ~dims true |> Tensor.of_typed)))
;;

let%test_unit "split device keys give distinct reproducible masks in one compiled call" =
  let%fox masks (key : (Value.t[@shape []]))
    : left:(Value.t[@shape [ 128 ]]) * right:(Value.t[@shape [ 128 ]])
    =
    let ~left, ~right = (Fox_random.split_device_key [@fox]) key in
    let mask = Fox_random.dropout_mask_from_key ~rate:0.5 ~dims:[: 128 :] [@fox] in
    ~left:(mask left), ~right:(mask right)
  in
  let run = Fox.jit ~result:`Host masks in
  let sample key =
    let ~left, ~right = run key in
    ~left:(Value.to_tensor_exn left), ~right:(Value.to_tensor_exn right)
  in
  let key = Value.of_i64 #0L in
  let ~left, ~right = sample key in
  assert (not (Tensor.allclose left right));
  let ~left:next_left, ~right:next_right = sample (Value.of_i64 #1L) in
  assert (not (Tensor.allclose left next_left));
  assert (not (Tensor.allclose right next_right));
  let ~left:again_left, ~right:again_right = sample key in
  assert (Tensor.allclose left again_left);
  assert (Tensor.allclose right again_right)
;;

let%test_unit "rematerializing dropout regenerates the forward mask in the pullback" =
  let%fox step ~(key : (Value.t[@shape []])) (x : (Value.t[@shape [ n ]]))
    : value:(Value.t[@shape [ n ]]) * cotangent:(Value.t[@shape [ n ]])
    =
    let%fox apply (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
      let ~left, .. = (Fox_random.split_device_key [@fox]) key in
      let mask =
        (Fox_random.dropout_mask_from_key ~rate:0.5 ~dims:(Value.dims x) [@fox]) left
      in
      (Fox_random.dropout ~rate:0.5 [@fox]) ~mask x
    in
    (Fox.vjp (Fox.remat apply) [@fox]) x ~cotangents:x
  in
  let key = Fox_random.device_key (Fox_random.key 42) in
  let x = Tensor.Typed.ones ~dims:[: 128 :] |> Value.of_typed_tensor in
  let in_tree_def =
    Fox.Spec.tree_of_t (Fox.Fn.input step) (~key, x) |> Value_tree.to_def
  in
  let expr = Fox.Fn.trace step ~in_tree_def in
  assert (
    List.exists expr.equations ~f:(fun { var; op } ->
      match op with
      | Random_bits { key = _; dims = [: 128 :] } -> Map.mem expr.replay_blocks var
      | _ -> false));
  (* With equal inputs and cotangents, inverted dropout applies the same elementwise
     multiplier in both directions. *)
  let ~value, ~cotangent = Fox.jit ~result:`Host step ~key x in
  assert (Tensor.allclose (Value.to_tensor_exn value) (Value.to_tensor_exn cotangent))
;;
