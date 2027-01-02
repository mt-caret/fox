open! Core
open! Fox_core
open! Expect_test_helpers_core

let torch_reference input ~f =
  Fox_torch.Pytorch.of_tensor input |> f |> Fox_torch.Pytorch.to_tensor
;;

let evaluate ~f input =
  let input = Value.of_tensor input in
  let eager = eval ~f:(fun () -> f input) |> Value.to_tensor_exn in
  let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f input) |> Value.to_tensor_exn in
  let jit =
    Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) input |> Value.to_tensor_exn
  in
  ~eager, ~torch, ~jit
;;

let check_output ~backend ~expected actual =
  if not (Tensor.allclose ~equal_nan:true expected actual)
  then
    raise_s
      [%message
        (backend : string) (expected : Tensor.With_shape.t) (actual : Tensor.With_shape.t)]
;;

let check ~f input ~expected =
  let ~eager, ~torch, ~jit = evaluate ~f input in
  check_output ~backend:"eager" ~expected eager;
  check_output ~backend:"torch" ~expected torch;
  check_output ~backend:"jit" ~expected jit
;;

let show ~f input =
  let ~eager, ~torch, ~jit = evaluate ~f input in
  check_output ~backend:"torch" ~expected:eager torch;
  check_output ~backend:"jit" ~expected:eager jit;
  print_s [%sexp (Value.of_tensor eager : Value.t)]
;;

let%expect_test "direct Float32 rounding straddles a tie inside a Bfloat16 bin" =
  let ulp = 0x1p-23 in
  let input =
    Tensor.of_list
      Float32
      (List.map [ 1.0625 -. ulp; 1.0625; 1.0625 +. ulp ] ~f:Float32.of_float)
  in
  show input ~f:Value.round_e4m3fn;
  [%expect {| (Tensor (1 1 1.125) (dims (3)) (type_ Float32)) |}]
;;

let compare_bfloat16_rounding ~f =
  let all =
    Tensor.init Bfloat16 ~dims:[: 65536 :] ~f:(fun i -> Bfloat16.of_bits_exn i.:(0))
  in
  let ~eager, ~torch, ~jit = evaluate ~f all in
  let differences actual =
    let actual = Tensor.to_typed_exn Bfloat16 actual in
    let count = ref 0 in
    Tensor.Typed.iteri (Tensor.to_typed_exn Bfloat16 eager) ~f:(fun index expected ->
      let got = Tensor.Typed.get actual index in
      let nan x = Float32.is_nan (Bfloat16.to_float32 x) in
      if Bfloat16.to_bits got <> Bfloat16.to_bits expected && not (nan got && nan expected)
      then Int.incr count);
    !count
  in
  print_s
    [%message
      ""
        ~torch_differences:(differences torch : int)
        ~jit_differences:(differences jit : int)]
;;

let%expect_test "E4M3FN round trips all Bfloat16 inputs through eager, Torch and XLA" =
  let f x = Value.cast (Value.round_e4m3fn (Value.cast x Float32)) Bfloat16 in
  let xs =
    [ -0.; 1. /. 1024.; 3. /. 1024.; 1.0625; 1.1875; 500.; Float.neg_infinity; Float.nan ]
  in
  show ~f (Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float));
  [%expect
    {| (Tensor (-0 0 0.00390625 1 1.25 448 -448 NAN) (dims (8)) (type_ Bfloat16)) |}];
  compare_bfloat16_rounding ~f;
  [%expect {|
    ((torch_differences 0)
     (jit_differences   0))
    |}]
;;

let%expect_test "E5M2 covers subnormals, ties and values outside the E4M3FN range" =
  let ulp = 0x1p-23 in
  let input =
    Tensor.of_list
      Float32
      (List.map [ 1.125 -. ulp; 1.125; 1.125 +. ulp; 1.375 ] ~f:Float32.of_float)
  in
  show input ~f:Value.round_e5m2;
  [%expect {| (Tensor (1 1 1.25 1.5) (dims (4)) (type_ Float32)) |}];
  let f x = Value.cast (Value.round_e5m2 (Value.cast x Float32)) Bfloat16 in
  let xs =
    [ -0.; 0x1p-17; 0x1p-16; 0x1.8p-16; 500.; 65536.; Float.neg_infinity; Float.nan ]
  in
  show ~f (Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float));
  [%expect
    {|
    (Tensor
      (-0 0 1.52587891E-05 3.05175781E-05 512 57344 -57344 NAN)
      (dims (8))
      (type_ Bfloat16))
    |}];
  compare_bfloat16_rounding ~f;
  [%expect {|
    ((torch_differences 0)
     (jit_differences   0))
    |}]
;;

let%expect_test "single-replica primitives agree across eager, JIT and Torch" =
  let x = Tensor.of_list Float [ 3.; -2. ] in
  show x ~f:(fun _ -> Fox.Parallel.axis_index ());
  [%expect {| (Tensor 0 Int64) |}];
  show x ~f:Fox.Parallel.pmean;
  [%expect {| (Tensor (3 -2) (dims (2)) (type_ Float)) |}];
  show (Tensor.of_list Int64 [ 1L; -7L ]) ~f:Fox.Parallel.psum;
  [%expect {| (Tensor (1 -7) (dims (2)) (type_ Int64)) |}]
;;

let%expect_test "casts round, truncate and saturate consistently" =
  let input =
    Tensor.of_list
      Float
      [ 1.25; -2.75; 0.; Float.infinity; Float.neg_infinity; Float.nan ]
  in
  show input ~f:(fun x -> Value.cast x Int64);
  [%expect
    {|
    (Tensor
      (1 -2 0 9223372036854775807 -9223372036854775808 0)
      (dims (6))
      (type_ Int64))
    |}];
  show input ~f:(fun x -> Value.cast x Bool);
  [%expect {| (Tensor (true true false true true true) (dims (6)) (type_ Bool)) |}];
  show (Tensor.of_list Bool [ true; false ]) ~f:(fun x -> Value.cast x Float32);
  [%expect {| (Tensor (1 0) (dims (2)) (type_ Float32)) |}];
  show
    (Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ])
    ~f:(fun x -> Value.cast (Value.cast x Bfloat16) Float32);
  [%expect {| (Tensor (1 1.015625) (dims (2)) (type_ Float32)) |}];
  show
    (Tensor.of_list Float [ 16_777_217.; 3.25 ])
    ~f:(fun x -> Value.cast (Value.cast x Float32) Float);
  [%expect {| (Tensor (16777216 3.25) (dims (2)) (type_ Float)) |}]
;;

let%test_unit "random bits agree across eager, JIT and Torch with runtime keys" =
  let f = Value.random_bits ~dims:[: 3; 5; 7 :] in
  let run = Staged.unstage (Fox_jit.jit' ~f ~result:`Host ()) in
  Quickcheck.test [%quickcheck.generator: int64] ~trials:32 ~f:(fun seed ->
    let key = Tensor.of_lit Int64 seed |> Value.of_tensor in
    let expected = eval ~f:(fun () -> f key) |> Value.to_tensor_exn in
    let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f key) |> Value.to_tensor_exn in
    assert (Tensor.allclose expected torch);
    assert (Tensor.allclose expected (Value.to_tensor_exn (run key))))
;;

let%expect_test "integer operations preserve all bits and wrap at 64 bits" =
  let data = Tensor.of_list Int64 [ 9_007_199_254_740_993L; Int64.max_value; -1L ] in
  let ones = Value.indices [: 1; 1; 1 :] in
  show data ~f:(Value.add ones);
  [%expect
    {| (Tensor (9007199254740994 -9223372036854775808 0) (dims (3)) (type_ Int64)) |}];
  show data ~f:(fun x -> Value.O.((x * x) - x > ones));
  [%expect {| (Tensor (true false true) (dims (3)) (type_ Bool)) |}];
  show data ~f:(fun x -> Value.max x);
  [%expect {| (Tensor 9223372036854775807 Int64) |}];
  show data ~f:(fun x ->
    Value.eq x (Value.maximum x ones) |> fun b -> Value.sum (Value.cast b Int64));
  [%expect {| (Tensor 2 Int64) |}];
  show (Tensor.indices [::]) ~f:(fun x -> Value.min x);
  [%expect {| (Tensor 9223372036854775807 Int64) |}]
;;

let%expect_test "argmax chooses the first maximum, or the first NaN" =
  let input =
    Tensor.of_list2_exn Float [ [ 1.; 2.; 2. ]; [ 3.; Float.nan; Float.nan ] ]
  in
  show input ~f:(Value.argmax ~dim:(-1));
  [%expect {| (Tensor (1 1) (dims (2)) (type_ Int64)) |}];
  show input ~f:(Value.argmax ~dim:0 ~keep_dims:true);
  [%expect {| (Tensor ((1 1 1)) (dims (1 3)) (type_ Int64)) |}];
  show
    (Tensor.of_list Int64 [ 9_007_199_254_740_992L; 9_007_199_254_740_993L ])
    ~f:(Value.argmax ~dim:0);
  [%expect {| (Tensor 1 Int64) |}];
  require_does_raise (fun () -> Tensor.argmax (Tensor.indices [::]) ~dim:0);
  [%expect
    {|
    ("infer_shape: Argmax: empty axis" (
      op (
        Argmax
        (value ((dims (0)) (type_ Int64)))
        (dim       0)
        (keep_dims false))))
    |}]
;;

let%expect_test "row-specific indexing and transposes accumulate repeated IDs" =
  let data = Tensor.of_list2_exn Float [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let indices = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 2L; 2L ]; [ 1L; 0L ] ]) in
  let f x = Value.take_along_axis x ~dim:(-1) ~indices in
  show data ~f;
  [%expect
    {|
    (Tensor
      ((3 3)
       (5 4))
      (dims (2 2))
      (type_ Float))
    |}];
  show data ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (f x)));
  [%expect
    {|
    (Tensor
      ((0 0 2)
       (1 1 0))
      (dims (2 3))
      (type_ Float))
    |}];
  show data ~f:(fun x ->
    Value.take_along_axis
      x
      ~dim:0
      ~indices:(Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 1L; 1L ] ])));
  [%expect {| (Tensor ((1 5 6)) (dims (1 3)) (type_ Float)) |}]
;;

let%expect_test "only float casts contribute to a gradient" =
  let data = Tensor.of_list Float [ 1.25; 2.75 ] in
  show data ~f:(fun x ->
    grad' ~x ~f:(fun x ->
      let y = Value.cast x Float32 in
      let disconnected = Value.cast (Value.cast x Int64) Float32 in
      Value.sum Value.O.((y * y) + disconnected)));
  [%expect {| (Tensor (2.5 5.5) (dims (2)) (type_ Float)) |}]
;;

let%test_unit "Int64 saturation includes the upper endpoint but preserves its predecessor"
  =
  let cast x = Value.cast x Int64 in
  let input step =
    [ -0x1p64; -0x1p63; -0x1p63 +. step; 0x1p63 -. step; 0x1p63; 0x1p64; Float.nan ]
  in
  let expected step =
    let low = Int64.(min_value + step) in
    Tensor.of_list
      Int64
      [ Int64.min_value
      ; Int64.min_value
      ; low
      ; Int64.neg low
      ; Int64.max_value
      ; Int64.max_value
      ; 0L
      ]
  in
  check (Tensor.of_list Float (input 0x1p10)) ~f:cast ~expected:(expected 1024L);
  check
    (Tensor.of_list Float32 (List.map (input 0x1p39) ~f:Float32.of_float))
    ~f:cast
    ~expected:(expected (Int64.shift_left 1L 39))
;;

let%test_unit "per-row indexing on a middle axis respects leading and trailing strides" =
  let data =
    Tensor.init Float ~dims:[: 2; 3; 2 :] ~f:(fun i ->
      Int.to_float ((6 * i.:(0)) + (2 * i.:(1)) + i.:(2)))
  in
  let output = [: 2; 2; 2 :] in
  let indices =
    Value.of_tensor
      (Tensor.reshape (Tensor.indices [: 2; 0; 2; 1; 0; 1; 1; 2 :]) ~dims:output)
  in
  let f x = Value.take_along_axis x ~dim:(-2) ~indices in
  check
    data
    ~f
    ~expected:
      (Tensor.reshape
         (Tensor.of_list Float [ 4.; 1.; 4.; 3.; 6.; 9.; 8.; 11. ])
         ~dims:output);
  check
    data
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (f x)))
    ~expected:
      (Tensor.reshape
         (Tensor.of_list Float [ 0.; 1.; 0.; 1.; 2.; 0.; 1.; 0.; 1.; 1.; 0.; 1. ])
         ~dims:(Tensor.dims data))
;;

let%test_unit "empty per-row reads and updates preserve the requested shapes" =
  let dims = [: 2; 0; 3 :] in
  let indices = Value.of_tensor (Tensor.reshape (Tensor.indices [::]) ~dims) in
  let empty = Tensor.zeros ~dims in
  List.iter [ 0; 4 ] ~f:(fun size ->
    let data = Tensor.zeros ~dims:[: 2; size; 3 :] in
    check data ~f:(fun x -> Value.take_along_axis x ~indices ~dim:1) ~expected:empty;
    check
      empty
      ~f:(fun x -> Value.scatter_add_along_axis x ~indices ~dim:1 ~size)
      ~expected:data)
;;

let%test_unit "stable logarithmic reductions handle large and infinite inputs" =
  let logits = Tensor.of_list2_exn Float [ [ 1000.; 0. ]; [ 1000.; 1000. ] ] in
  let log_two = Float.log 2. in
  check
    logits
    ~f:(Value.log_softmax ~dim:(-1))
    ~expected:(Tensor.of_list2_exn Float [ [ 0.; -1000. ]; [ -.log_two; -.log_two ] ]);
  check
    logits
    ~f:(Value.logsumexp ~dims:(`Just [ 1 ]) ~keep_dims:true)
    ~expected:(Tensor.of_list2_exn Float [ [ 1000. ]; [ 1000. +. log_two ] ]);
  let infinite =
    Tensor.of_list2_exn
      Float
      [ [ Float.infinity; 0. ]; [ Float.neg_infinity; Float.neg_infinity ] ]
  in
  check
    infinite
    ~f:(Value.logsumexp ~dims:(`Just [ 1 ]))
    ~expected:(Tensor.of_list Float [ Float.infinity; Float.neg_infinity ]);
  check
    (Tensor.zeros ~dims:[: 2; 0 :])
    ~f:(Value.logsumexp ~dims:(`Just [ 1 ]))
    ~expected:(Tensor.of_list Float [ Float.neg_infinity; Float.neg_infinity ])
;;

let%test_unit "logsumexp reduces nonadjacent axes or all axes by default" =
  let input =
    Tensor.of_list
      Float
      [ 1000.; 999.; 2.; 3.; -1000.; -1001.; 998.; 999.; 4.; 5.; -999.; -998. ]
    |> Tensor.reshape ~dims:[: 2; 3; 2 :]
  in
  List.iter [ false; true ] ~f:(fun keep_dims ->
    let expected dim =
      torch_reference input ~f:(Torch.Tensor.logsumexp ~dim ~keepdim:keep_dims)
    in
    check
      input
      ~f:(Value.logsumexp ~dims:(`Just [ -1; 0 ]) ~keep_dims)
      ~expected:(expected [ 0; 2 ]);
    check input ~f:(Value.logsumexp ~keep_dims) ~expected:(expected [ 0; 1; 2 ]));
  let scalar = Tensor.of_lit Float 1000. in
  check scalar ~f:(fun x -> Value.logsumexp x) ~expected:scalar
;;

let%test_unit "softmax and log-softmax linearize along the requested axis" =
  let matrix = Tensor.of_list2_exn Float in
  let input = matrix [ [ 1000.; 0. ]; [ 1000.; Float.neg_infinity ] ] in
  let tangent = matrix [ [ 3.; 5. ]; [ 1.; 7. ] ] |> Value.of_tensor in
  let check_both f ~jvp ~vjp =
    check
      input
      ~f:(fun primal ->
        let ~value:_, ~tangent = jvp' ~f ~primal ~tangent in
        tangent)
      ~expected:(matrix jvp);
    check input ~f:(fun primal -> snd (vjp' ~f ~primal) tangent) ~expected:(matrix vjp)
  in
  (* The first column splits its mass evenly. The second masks the lower row. *)
  let expected = [ [ 0.5; 0. ]; [ -0.5; 0. ] ] in
  check_both (Value.softmax ~dim:(-2)) ~jvp:expected ~vjp:expected;
  check_both
    (Value.log_softmax ~dim:0)
    ~jvp:[ [ 1.; 0. ]; [ -1.; 2. ] ]
    ~vjp:[ [ 1.; -7. ]; [ -1.; 7. ] ];
  let undefined =
    matrix [ [ Float.infinity; 0. ]; [ Float.neg_infinity; Float.neg_infinity ] ]
  in
  let expected = matrix [ [ Float.nan; Float.nan ]; [ Float.nan; Float.nan ] ] in
  List.iter
    [ Value.softmax ~dim:1; Value.log_softmax ~dim:1 ]
    ~f:(fun f ->
      check
        undefined
        ~f:(fun primal ->
          let ~value:_, ~tangent = jvp' ~f ~primal ~tangent in
          tangent)
        ~expected)
;;

let%test_unit "a nested JVP differentiates through the softmax probabilities" =
  let tangent = Tensor.of_list Float [ 1.; 0. ] |> Value.of_tensor in
  let differentiate f primal =
    let ~value:_, ~tangent = jvp' ~f ~primal ~tangent in
    tangent
  in
  (* At probabilities [3/4, 1/4], the first component's second derivative is p (1 - p)
     (1 - 2p). *)
  check
    (Tensor.of_list Float [ Float.log 3.; 0. ])
    ~f:(differentiate (differentiate (Value.softmax ~dim:0)))
    ~expected:(Tensor.of_list Float [ -0.09375; 0.09375 ])
;;

let%test_unit "softmax pullbacks use the custom derivative through nested transforms" =
  let input = Tensor.of_list Float [ Float.log 3.; 0. ] in
  let direction = Value.of_tensor (Tensor.of_list Float [ 1.; 0. ]) in
  let first x = Value.sum (Value.mul direction x) in
  let check_rule f expected =
    let expected = Tensor.of_list Float [ expected; -.expected ] in
    let pullback primal = snd (vjp' ~f ~primal) direction in
    let forward_over_reverse primal =
      let ~value:_, ~tangent = jvp' ~f:pullback ~primal ~tangent:direction in
      tangent
    in
    let reverse_over_reverse x =
      grad' ~x ~f:(fun x -> first (grad' ~x ~f:(fun x -> first (f x))))
    in
    List.iter [ forward_over_reverse; reverse_over_reverse ] ~f:(fun f ->
      check input ~f ~expected;
      (* Differentiating the stabilizing maximum builds a tie mask. Its derivative cancels
         algebraically, so ordinary finite inputs can hide the fallback. *)
      let expr = build_expr' ~in_dims:[: 2 :] ~f in
      List.iter expr.equations ~f:(fun eq ->
        match eq.op with
        | Binary (Eq, _, _) -> failwith "Differentiated the stabilizing maximum"
        | _ -> ()))
  in
  check_rule (Value.softmax ~dim:0) (-0.09375);
  check_rule (Value.log_softmax ~dim:0) (-0.1875)
;;

let%test_unit "logsumexp on an empty reduced axis is constant" =
  let input = Tensor.zeros ~dims:[: 2; 0 :] in
  let tangent = Value.of_tensor input in
  List.iter [ false; true ] ~f:(fun keep_dims ->
    let f x = Value.logsumexp x ~dims:(`Just [ -1 ]) ~keep_dims in
    let dims = if keep_dims then [: 2; 1 :] else [: 2 :] in
    check
      input
      ~f:(fun primal ->
        let ~value:_, ~tangent = jvp' ~f ~primal ~tangent in
        tangent)
      ~expected:(Tensor.zeros ~dims);
    check input ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (f x))) ~expected:input);
  check
    (Tensor.zeros ~dims:[: 0; 2 :])
    ~f:(Value.logsumexp ~dims:(`Just [ 1 ]))
    ~expected:(Tensor.zeros ~dims:[: 0 :]);
  let input = Tensor.zeros ~dims:[: 2; 3; 0 :] in
  let f x = Value.logsumexp x ~dims:(`Just [ 0; -1 ]) in
  check input ~f ~expected:(Tensor.of_list Float (List.create ~len:3 Float.neg_infinity));
  check
    input
    ~f:(fun primal ->
      let ~value:_, ~tangent = jvp' ~f ~primal ~tangent:(Value.of_tensor input) in
      tangent)
    ~expected:(Tensor.zeros ~dims:[: 3 :]);
  check
    input
    ~f:(fun x -> Value.logsumexp x)
    ~expected:(Tensor.of_lit Float Float.neg_infinity)
;;

let%test_unit "Float32 logsumexp shares the gradient at ties and ignores masked entries" =
  let matrix = Tensor.of_list2_exn Float32 in
  let inf = Float32.neg_infinity in
  let input = matrix [ [ 1000.s; 1000.s ]; [ 0.s; inf ]; [ inf; inf ] ] in
  check
    input
    ~f:(fun x ->
      grad' ~x ~f:(fun x -> Value.logsumexp x ~dims:(`Just [ 1 ]) |> Value.sum))
    ~expected:(matrix [ [ 0.5s; 0.5s ]; [ 1.s; 0.s ]; [ Float32.nan; Float32.nan ] ])
;;

let%test_unit "GELU and SiLU match PyTorch at ordinary inputs" =
  let input = Tensor.of_list Float [ -2.; -0.5; 0.; 0.5; 2. ] in
  check
    input
    ~f:Value.gelu
    ~expected:(torch_reference input ~f:(Torch.Tensor.gelu ~approximate:"none"));
  check input ~f:Value.silu ~expected:(torch_reference input ~f:Torch.Tensor.silu)
;;

let%test_unit "smooth activations handle large magnitudes" =
  let input = Tensor.of_list Float [ -1000.; 0.; 1000. ] in
  List.iter [ Value.gelu; Value.silu ] ~f:(fun f ->
    check input ~f ~expected:(Tensor.of_list Float [ 0.; 0.; 1000. ]));
  List.iter [ Value.tanh; Value.erf ] ~f:(fun f ->
    check input ~f ~expected:(Tensor.of_list Float [ -1.; 0.; 1. ]))
;;

let shaped dims values = Tensor.of_list Float values |> Tensor.reshape ~dims

let%test_unit "channels-last convolution and pooling in time" =
  let signal = shaped [: 1; 5; 1 :] [ 1.; 2.; 3.; 4.; 5. ] in
  let kernel = shaped [: 3; 1; 1 :] [ 1.; -2.; 3. ] |> Value.of_tensor in
  check
    signal
    ~f:(fun x ->
      Value.conv1d ~padding:(~before:2, ~after:2) ~stride:2 ~dilation:2 x ~kernel)
    ~expected:(shaped [: 1; 3; 1 :] [ 7.; 10.; -7. ]);
  check
    signal
    ~f:(fun x -> Value.max_pool1d ~stride:2 x ~window:3)
    ~expected:(shaped [: 1; 2; 1 :] [ 3.; 5. ]);
  check
    signal
    ~f:(fun x -> Value.avg_pool1d ~stride:2 x ~window:3)
    ~expected:(shaped [: 1; 2; 1 :] [ 2.; 4. ]);
  check
    signal
    ~f:(fun x -> Value.max_pool1d x ~window:2)
    ~expected:(shaped [: 1; 2; 1 :] [ 2.; 4. ]);
  check
    signal
    ~f:(fun x -> Value.avg_pool1d x ~window:2)
    ~expected:(shaped [: 1; 2; 1 :] [ 1.5; 3.5 ]);
  check
    signal
    ~f:(fun x -> Value.max_pool1d x ~window:6)
    ~expected:(Tensor.zeros ~dims:[: 1; 0; 1 :])
;;

let%test_unit "channels-last image operations preserve window order and overlap" =
  let image = shaped [: 1; 3; 3; 1 :] [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8.; 9. ] in
  let out values = shaped [: 1; 2; 2; 1 :] values in
  let kernel = shaped [: 2; 2; 1; 1 :] [ 1.; 2.; 3.; 4. ] |> Value.of_tensor in
  let f x = Value.conv2d x ~kernel in
  check image ~f ~expected:(out [ 37.; 47.; 67.; 77. ]);
  check
    image
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (f x)))
    ~expected:(shaped [: 1; 3; 3; 1 :] [ 1.; 3.; 2.; 4.; 10.; 6.; 3.; 7.; 4. ]);
  let window = ~height:2, ~width:2 in
  let stride = ~height:1, ~width:1 in
  check
    image
    ~f:(fun x -> Value.max_pool2d x ~stride ~window)
    ~expected:(out [ 5.; 6.; 8.; 9. ]);
  check
    image
    ~f:(fun x -> Value.avg_pool2d x ~stride ~window)
    ~expected:(out [ 3.; 4.; 6.; 7. ])
;;

let%test_unit "max pooling shares the gradient equally among tied maxima" =
  let dims = [: 1; 2; 2; 1 :] in
  let f x = Value.max_pool2d x ~window:(~height:2, ~width:2) |> Value.sum in
  (* Taking each row's maximum first would give half the gradient to the lone maximum in
     the second row. *)
  let third = 1. /. 3. in
  check
    (shaped dims [ 1.; 1.; 1.; 0. ])
    ~f:(fun x -> grad' ~x ~f)
    ~expected:(shaped dims [ third; third; third; 0. ])
;;

(* Use native libtorch kernels as an independent reference. Interpreting the Fox
   decomposition with Pytorch.handle alone would miss shared axis-order mistakes. *)
module Native = struct
  module T = Torch.Tensor
  module Pytorch = Fox_torch.Pytorch

  let data dims =
    Tensor.init Float ~dims ~f:(fun index ->
      let key = Iarray.fold index ~init:0 ~f:(fun acc i -> (acc * 11) + i) in
      Float.of_int ((key % 29) - 14))
  ;;

  let permute tensor ~dims = Pytorch.of_tensor tensor |> T.permute ~dims

  let check_spatial input ~axes ~f reference =
    let expected = T.permute reference ~dims:axes |> T.contiguous |> Pytorch.to_tensor in
    check input ~f ~expected
  ;;

  let%test_unit "batched multichannel temporal operations match native Torch" =
    let signal = data [: 2; 9; 2 :] in
    let kernel = data [: 3; 2; 3 :] in
    let x = permute signal ~dims:[ 0; 2; 1 ] in
    let weight = permute kernel ~dims:[ 2; 1; 0 ] in
    let kernel = Value.of_tensor kernel in
    let check = check_spatial signal ~axes:[ 0; 2; 1 ] in
    check
      ~f:(fun x ->
        Value.conv1d x ~kernel ~stride:2 ~dilation:2 ~padding:(~before:1, ~after:2))
      (T.conv1d
         (T.constant_pad_nd x ~pad:[ 1; 2 ])
         ~weight
         ~bias:None
         ~stride:[ 2 ]
         ~padding:[ 0 ]
         ~dilation:[ 2 ]
         ~groups:1);
    check
      ~f:(fun x -> Value.max_pool1d x ~window:3 ~stride:2)
      (T.max_pool1d
         x
         ~kernel_size:[ 3 ]
         ~stride:[ 2 ]
         ~padding:[ 0 ]
         ~dilation:[ 1 ]
         ~ceil_mode:false);
    check
      ~f:(fun x -> Value.avg_pool1d x ~window:3 ~stride:2)
      (T.avg_pool1d
         x
         ~kernel_size:[ 3 ]
         ~stride:[ 2 ]
         ~padding:[ 0 ]
         ~ceil_mode:false
         ~count_include_pad:false)
  ;;

  let%test_unit "asymmetric spatial operations match native Torch" =
    let image = data [: 2; 6; 7; 2 :] in
    let kernel = data [: 2; 3; 2; 3 :] in
    let x = permute image ~dims:[ 0; 3; 1; 2 ] in
    let weight = permute kernel ~dims:[ 3; 2; 0; 1 ] in
    let kernel = Value.of_tensor kernel in
    let check = check_spatial image ~axes:[ 0; 2; 3; 1 ] in
    let stride = ~height:2, ~width:1 in
    let dilation = ~height:1, ~width:2 in
    let window = ~height:2, ~width:3 in
    let padding = ~height:(~before:1, ~after:0), ~width:(~before:0, ~after:2) in
    check
      ~f:(fun x -> Value.conv2d x ~kernel ~stride ~dilation ~padding)
      (T.conv2d
         (T.constant_pad_nd x ~pad:[ 0; 2; 1; 0 ])
         weight
         None
         ~stride:(2, 1)
         ~dilation:(1, 2));
    check
      ~f:(fun x -> Value.max_pool2d x ~window ~stride)
      (T.max_pool2d x ~ksize:(2, 3) ~stride:(2, 1));
    check
      ~f:(fun x -> Value.avg_pool2d x ~window ~stride)
      (T.avg_pool2d x ~ksize:(2, 3) ~stride:(2, 1));
    check
      ~f:(fun x -> Value.max_pool2d x ~window)
      (T.max_pool2d x ~ksize:(2, 3) ~stride:(2, 3));
    check
      ~f:(fun x -> Value.avg_pool2d x ~window)
      (T.avg_pool2d x ~ksize:(2, 3) ~stride:(2, 3))
  ;;

  let%test_unit "prefix sums along an inner axis match native Torch, including length \
                 zero"
    =
    List.iter [ 0; 5 ] ~f:(fun size ->
      let input = data [: 2; size; 3 :] in
      let x = Pytorch.of_tensor input in
      let expected = T.cumsum x ~dim:1 ~dtype:(T.kind x) |> Pytorch.to_tensor in
      check input ~f:(Value.cumsum ~dim:1) ~expected)
  ;;
end

let%expect_test "zero padding preserves dtype" =
  show
    (Tensor.indices [: 1; 2 :])
    ~f:(fun x -> Value.pad x ~padding:[: ~before:1, ~after:2 :]);
  [%expect {| (Tensor (0 1 2 0 0) (dims (5)) (type_ Int64)) |}];
  show (Tensor.of_list Bool [ true ]) ~f:(fun x ->
    Value.pad x ~padding:[: ~before:0, ~after:1 :]);
  [%expect {| (Tensor (true false) (dims (2)) (type_ Bool)) |}]
;;

let%expect_test "cumulative sums and their transposes handle non-power-of-two lengths" =
  let input = Tensor.of_list Float [ 1.; 2.; 3.; 4.; 5. ] in
  show input ~f:(Value.cumsum ~dim:(-1));
  [%expect {| (Tensor (1 3 6 10 15) (dims (5)) (type_ Float)) |}];
  show input ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (Value.cumsum x ~dim:0)));
  [%expect {| (Tensor (5 4 3 2 1) (dims (5)) (type_ Float)) |}];
  show (Tensor.indices [: 1; 2; 3 :]) ~f:(Value.cumsum ~dim:0);
  [%expect {| (Tensor (1 3 6) (dims (3)) (type_ Int64)) |}]
;;

let%expect_test "a descending sort orders each row" =
  show
    (Tensor.of_list2_exn Float [ [ 1.; 3.; 2. ]; [ 5.; 4.; 6. ] ])
    ~f:(fun x -> Value.sort x ~dim:1 ~descending:true);
  [%expect
    {|
    (Tensor
      ((3 2 1)
       (6 5 4))
      (dims (2 3))
      (type_ Float))
    |}]
;;

let%expect_test "top_k reports both k and the axis size" =
  let data = Tensor.of_list Float [ 1.; 2.; 3.; 4.; 5. ] in
  require_does_raise (fun () -> Tensor.top_k data ~k:(-1));
  [%expect {| (Invalid_argument "top_k: k = -1 is outside 0..5") |}];
  require_does_raise (fun () -> Tensor.top_k data ~k:6);
  [%expect {| (Invalid_argument "top_k: k = 6 is outside 0..5") |}]
;;

let%expect_test "stable argsort places NaNs after numbers, even on non-power-of-two axes" =
  let data = Tensor.of_list Float [ Float.nan; 1.; -2.; 1.; Float.nan ] in
  show data ~f:(fun x -> Value.argsort x ~dim:(-1));
  [%expect {| (Tensor (2 1 3 0 4) (dims (5)) (type_ Int64)) |}];
  show data ~f:(fun x -> Value.argsort x ~dim:0 ~descending:true);
  [%expect {| (Tensor (0 4 1 3 2) (dims (5)) (type_ Int64)) |}];
  show data ~f:(fun x -> Value.sort x ~dim:0);
  [%expect {| (Tensor (-2 1 1 NAN NAN) (dims (5)) (type_ Float)) |}];
  show (Tensor.indices [::]) ~f:(fun x -> Value.argsort x ~dim:0);
  [%expect {| (Tensor ((dims (0))) (dims (0)) (type_ Int64)) |}];
  show
    (Tensor.of_list2_exn Int64 [ [ 2L; 1L ]; [ 4L; 2L ]; [ 1L; 2L ] ])
    ~f:(fun x -> Value.sort x ~dim:0);
  [%expect
    {|
    (Tensor
      ((1 1)
       (2 2)
       (4 2))
      (dims (3 2))
      (type_ Int64))
    |}]
;;

let%expect_test "top_k returns descending values and stable IDs, and transposes by \
                 scattering"
  =
  let data = Tensor.of_list Float [ 1.; 3.; 1.; 2.; 2. ] in
  let values x =
    let ~values, ~indices:_ = Value.top_k x ~k:2 in
    values
  in
  let indices x =
    let ~values:_, ~indices = Value.top_k x ~k:2 in
    indices
  in
  show data ~f:values;
  show data ~f:indices;
  [%expect
    {|
    (Tensor (3 2) (dims (2)) (type_ Float))
    (Tensor (1 3) (dims (2)) (type_ Int64))
    |}];
  show data ~f:(fun x ->
    grad' ~x ~f:(fun x ->
      let weights = Value.of_tensor (Tensor.of_list Float [ 3.; 7. ]) in
      Value.mul weights (values x) |> Value.sum));
  [%expect {| (Tensor (0 3 0 7 0) (dims (5)) (type_ Float)) |}]
;;

let%test_unit "sort and zero-length top-k handle empty axes and batches" =
  List.iter
    [ [: 2; 0 :]; [: 0; 3 :] ]
    ~f:(fun dims ->
      let input = Tensor.zeros ~dims in
      check input ~f:(fun x -> Value.sort x ~dim:1) ~expected:input;
      check
        input
        ~f:(fun x ->
          let ~values, ~indices:_ = Value.top_k x ~k:0 in
          values)
        ~expected:(Tensor.zeros ~dims:[: dims.:(0); 0 :]))
;;

let%expect_test "stable top-k orders NaNs and signed zeros along a non-last axis" =
  let input =
    Tensor.of_list2_exn Float32 [ [ -0.s; 1.s ]; [ 0.s; Float32.nan ]; [ -1.s; 2.s ] ]
  in
  show input ~f:(fun x ->
    let ~indices, ~values:_ = Value.top_k x ~dim:0 ~k:2 in
    indices);
  [%expect
    {|
      (Tensor
        ((0 1)
         (1 2))
        (dims (2 2))
        (type_ Int64))
      |}];
  show
    (Tensor.of_list Int64 [ Int64.min_value; Int64.max_value; 42L ])
    ~f:(fun x ->
      let ~values, ~indices:_ = Value.top_k x ~k:2 in
      values);
  [%expect {| (Tensor (9223372036854775807 42) (dims (2)) (type_ Int64)) |}];
  require_does_raise (fun () -> Tensor.top_k (Tensor.of_list Bool [ true ]) ~k:1);
  [%expect
    {|
    ("infer_shape: Argsort: Bool not supported" (
      op (
        Argsort
        (value ((dims (1)) (type_ Bool)))
        (dim        0)
        (descending true))))
    |}]
;;

let%expect_test "Float32 gradients passing through an explicit Bfloat16 cast round once" =
  let input = Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ] in
  let rhs = Value.of_tensor (Tensor.cast input Bfloat16) in
  let dot x = Value.matmul ~out_type:(T Float32) (Value.cast x Bfloat16) rhs in
  show input ~f:dot;
  [%expect {| (Tensor 2.03149414 Float32) |}];
  (* The upstream factor is exactly representable in Float32 but not Bfloat16. *)
  show input ~f:(fun x -> grad' ~x ~f:(fun x -> Value.scale (dot x) 1.00390625));
  [%expect {| (Tensor (1 1.0234375) (dims (2)) (type_ Float32)) |}]
;;

let bfloat16_vector xs = Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float)

let%expect_test "Bfloat16 argsort keeps the order of signed zeros and distinct NaNs" =
  let input =
    Tensor.of_list
      Bfloat16
      (List.map [ 0x7fc1; 0; 0x8000; 0xff80; 0x7f80; 0xffc2 ] ~f:Bfloat16.of_bits_exn)
  in
  show input ~f:(Value.argsort ~dim:0);
  [%expect {| (Tensor (3 1 2 4 0 5) (dims (6)) (type_ Int64)) |}];
  show input ~f:(Value.argsort ~dim:0 ~descending:true);
  [%expect {| (Tensor (0 5 4 1 2 3) (dims (6)) (type_ Int64)) |}]
;;

let%expect_test "bfloat16 casts, matmul and reverse mode keep stored precision" =
  let stored = bfloat16_vector [ 1.; 1.015625 ] in
  show
    (Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ])
    ~f:(fun x -> Value.cast x Bfloat16);
  [%expect {| (Tensor (1 1.015625) (dims (2)) (type_ Bfloat16)) |}];
  show stored ~f:(fun x -> Value.cast x Float32);
  [%expect {| (Tensor (1 1.015625) (dims (2)) (type_ Float32)) |}];
  let dot x = Value.matmul x x in
  show stored ~f:dot;
  [%expect {| (Tensor 2.03125 Bfloat16) |}];
  show stored ~f:(fun x -> grad' ~x ~f:dot);
  [%expect {| (Tensor (2 2.03125) (dims (2)) (type_ Bfloat16)) |}];
  (* The low bits would disappear if accumulation or output rounded to Bfloat16. *)
  let wide_dot x = Value.matmul ~out_type:(T Float32) x x in
  show stored ~f:wide_dot;
  [%expect {| (Tensor 2.03149414 Float32) |}];
  show stored ~f:(fun x -> grad' ~x ~f:wide_dot);
  [%expect {| (Tensor (2 2.03125) (dims (2)) (type_ Bfloat16)) |}];
  show
    (Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ])
    ~f:(fun x -> grad' ~x ~f:(fun x -> wide_dot (Value.cast x Bfloat16)));
  [%expect {| (Tensor (2 2.03125) (dims (2)) (type_ Float32)) |}];
  require_does_raise (fun () ->
    Tensor.matmul ~out_type:(T Float32) stored (Tensor.cast stored Float32));
  [%expect
    {|
      ("infer_shape: Matmul: type mismatch" (
        op (
          Matmul
          (lhs ((dims (2)) (type_ Bfloat16)))
          (rhs ((dims (2)) (type_ Float32)))
          (precision Default)
          (out_type  Float32))))
      |}];
  require_does_raise (fun () -> Tensor.matmul ~out_type:(T Float) stored stored);
  [%expect
    {|
    ("infer_shape: Matmul: unsupported output type"
     (op (
       Matmul
       (lhs ((dims (2)) (type_ Bfloat16)))
       (rhs ((dims (2)) (type_ Bfloat16)))
       (precision Default)
       (out_type  Float))))
    |}]
;;

let%expect_test "Bfloat16 reductions accumulate in Float32 before rounding" =
  let n = 1000 in
  let ones =
    Tensor.Typed.create Bfloat16 ~dims:[: n :] (Bfloat16.of_float 1.) |> Tensor.of_typed
  in
  let indices = Value.indices (Iarray.init n ~f:(fun _ -> 0)) in
  (* (1 + 2^-6)^2 - (1 + 2^-5) is zero if the first product rounds prematurely. *)
  show
    (bfloat16_vector [ 1.015625; -1. ])
    ~f:(fun x -> Value.matmul x (Value.of_tensor (bfloat16_vector [ 1.015625; 1.03125 ])));
  [%expect {| (Tensor 0.000244140625 Bfloat16) |}];
  show
    (bfloat16_vector [ 1.; 2. ])
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.gather x ~dim:0 ~indices |> Value.sum));
  [%expect {| (Tensor (1000 0) (dims (2)) (type_ Bfloat16)) |}];
  show ones ~f:(fun x -> Value.sum x);
  [%expect {| (Tensor 1000 Bfloat16) |}];
  show ones ~f:(fun x -> Value.mean x);
  [%expect {| (Tensor 1 Bfloat16) |}];
  (* Rounding the sum before dividing by seven would round the mean up. *)
  show
    (bfloat16_vector [ 1.; 1.; 1.; 1.; 1.0078125; 1.0078125; 1.0078125 ])
    ~f:(fun x -> Value.mean x);
  [%expect {| (Tensor 1 Bfloat16) |}];
  (* Rounding the midpoint to 1 would double the variance. *)
  show (bfloat16_vector [ 1.; 1.0078125 ]) ~f:(fun x -> Value.var x ~correction:false);
  [%expect {| (Tensor 1.52587891E-05 Bfloat16) |}];
  show ones ~f:(fun x -> Value.scatter_add x ~dim:0 ~indices ~size:2);
  [%expect {| (Tensor (1000 0) (dims (2)) (type_ Bfloat16)) |}];
  show ones ~f:(fun x -> Value.scatter_add_along_axis x ~dim:0 ~indices ~size:2);
  [%expect {| (Tensor (1000 0) (dims (2)) (type_ Bfloat16)) |}];
  show (bfloat16_vector [ 1.; 0x1p-8; 0x1p-8 ]) ~f:(fun x -> Value.sum x);
  [%expect {| (Tensor 1.0078125 Bfloat16) |}];
  show (Tensor.of_lit Float32 1.s) ~f:(fun x ->
    grad' ~x ~f:(fun x ->
      Value.cast x Bfloat16 |> Value.broadcast ~dims:[: n :] |> Value.sum));
  [%expect {| (Tensor 1000 Float32) |}]
;;

let%expect_test "Bfloat16 sigmoid rounds once" =
  show (bfloat16_vector [ -0.25; 0.25 ]) ~f:Value.sigmoid;
  [%expect {| (Tensor (0.4375 0.5625) (dims (2)) (type_ Bfloat16)) |}]
;;

let%expect_test "Bfloat16 comparisons order negative values and NaN as floats" =
  let x = bfloat16_vector [ -2.; -1.; 1.; Float.nan ] in
  let against compare x =
    compare x (Value.broadcast (Value.scalar_like x (-1.5)) ~dims:(Value.dims x))
  in
  show x ~f:(against Value.lt);
  [%expect {| (Tensor (true false false false) (dims (4)) (type_ Bool)) |}];
  show x ~f:(against Value.gt);
  [%expect {| (Tensor (false true true false) (dims (4)) (type_ Bool)) |}];
  show x ~f:(fun x -> Value.eq x x);
  [%expect {| (Tensor (true true true false) (dims (4)) (type_ Bool)) |}]
;;

let%expect_test "gather and scatter preserve empty row shapes on all three backends" =
  let x = Tensor.of_list Float32 [] in
  show ~f:Fox.Parallel.all_gather x;
  [%expect {| (Tensor ((dims (1 0))) (dims (1 0)) (type_ Float32)) |}];
  show ~f:Fox.Parallel.psum_scatter (Tensor.reshape x ~dims:[: 1; 0 :]);
  [%expect {| (Tensor ((dims (0))) (dims (0)) (type_ Float32)) |}]
;;

let%expect_test "a shared Bfloat16 gradient rounds after contracting the batch" =
  (* Per-batch rounding would lose 1/256 in the first partial sum. *)
  let x =
    bfloat16_vector [ 1.; 1. /. 256.; -1.; 0. ]
    |> Tensor.reshape ~dims:[: 2; 2; 1 :]
    |> Value.of_tensor
  in
  let weight = bfloat16_vector [ 1. ] |> Tensor.reshape ~dims:[: 1; 1 :] in
  let run ~broadcast =
    show weight ~f:(fun w ->
      grad' ~x:w ~f:(fun w ->
        let w = if broadcast then Value.broadcast w ~dims:[: 2; 1; 1 :] else w in
        Value.sum (Value.matmul x w)))
  in
  run ~broadcast:false;
  [%expect {| (Tensor ((0.00390625)) (dims (1 1)) (type_ Bfloat16)) |}];
  run ~broadcast:true;
  [%expect {| (Tensor ((0)) (dims (1 1)) (type_ Bfloat16)) |}]
;;

let%expect_test "an empty batch still has a zero gradient for a shared weight" =
  let x = Tensor.zeros ~dims:[: 2; 0; 4; 2 :] |> Value.of_tensor in
  let w = Tensor.of_list Float [ 1.; 2. ] |> Tensor.reshape ~dims:[: 1; 2; 1 :] in
  show w ~f:(fun w -> grad' ~x:w ~f:(fun w -> Value.sum (Value.matmul x w)));
  [%expect
    {|
    (Tensor
      ((
        (0)
        (0)))
      (dims (1 2 1))
      (type_ Float))
    |}]
;;

let%expect_test "scan runs the same body through eager Torch primitives" =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    ~carry:(Value.add carry input), ~output:(Value.mul carry input)
  in
  let inputs = Value.of_tensor (Tensor.of_list Float [ 2.; 3.; 5. ]) in
  let ~carry, ~outputs =
    Fox_torch.Pytorch.handle ~f:(fun () ->
      Fox.Control.scan step ~init:(Value.of_float 1.) inputs)
  in
  print_s [%message (carry : Value.t) (outputs : Value.t)];
  [%expect
    {|
    ((carry (Tensor 11 Float))
     (outputs (Tensor (2 9 30) (dims (3)) (type_ Float))))
    |}]
;;

let%expect_test "a Torch pullback selects the same conditional as its primal" =
  let%fox piecewise (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
    let%fox negate (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.neg x in
    Fox.Control.cond
      ~predicate:(Value.gt x (Value.of_float 0.))
      ~on_true:square
      ~on_false:negate
      x
  in
  let run x =
    let ~value, ~gradient =
      Fox_torch.Pytorch.handle ~f:(fun () ->
        (Fox.grad_and_value piecewise [@fox]) (Value.of_float x))
    in
    print_s [%message (value : Value.t) (gradient : Value.t)]
  in
  run 3.;
  [%expect {|
    ((value    (Tensor 9 Float))
     (gradient (Tensor 6 Float)))
    |}];
  run (-3.);
  [%expect {|
    ((value    (Tensor 3  Float))
     (gradient (Tensor -1 Float)))
    |}]
;;

let%expect_test "block-scale outlier isolation agrees on eager, Torch and XLA" =
  let module B = Fox_nn.Block_fp8 in
  let input =
    Tensor.init Float32 ~dims:[: 2; 129 :] ~f:(fun i ->
      match i.:(0), i.:(1) with
      | 0, 0 -> 448000.s
      | _, 128 -> 0.s
      | _ -> 1.s)
  in
  let run format =
    let f = B.quantize ~format ~operand:Weight in
    show input ~f:(fun x ->
      let ~values:_, ~scales = (f [@fox]) x in
      scales)
  in
  run Blockwise;
  [%expect {| (Tensor ((1000 1)) (dims (1 2)) (type_ Float32)) |}];
  run Mxfp8;
  [%expect
    {|
    (Tensor
      ((1024       0.00390625 0.00390625 0.00390625 1)
       (0.00390625 0.00390625 0.00390625 0.00390625 1))
      (dims (2 5))
      (type_ Float32))
    |}]
;;

let%expect_test "a block FP8 pullback recalibrates transposed inputs on Torch" =
  let module B = Fox_nn.Block_fp8 in
  let input = Tensor.of_list2_exn Float32 [ [ 65536.s; 0.0625s ]; [ 2.s; 3.s ] ] in
  let weight = Value.of_tensor (Tensor.of_list2_exn Float32 [ [ 5.s ]; [ 1.s ] ]) in
  let cotangents = Value.of_tensor (Tensor.of_list2_exn Float32 [ [ 448.s ]; [ 2.s ] ]) in
  let run format =
    let pull = Fox.vjp (B.linear ~format) in
    show input ~f:(fun x ->
      let ~value:_, ~cotangent:(~bias:_, ~weight, _) =
        (pull [@fox]) ~weight x ~cotangents
      in
      weight)
  in
  run Blockwise;
  [%expect
    {|
    (Tensor
      ((29360132)
       (33))
      (dims (2 1))
      (type_ Float32))
    |}];
  run Mxfp8;
  [%expect
    {|
    (Tensor
      ((29360132)
       (34))
      (dims (2 1))
      (type_ Float32))
    |}]
;;
