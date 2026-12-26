open! Core
open! Fox_core

let check ~f input ~expected =
  let input = Value.of_tensor input in
  let check output =
    let actual = Value.to_tensor_exn output in
    if not (Tensor.allclose ~equal_nan:true expected actual)
    then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
  in
  check (eval ~f:(fun () -> f input));
  check (Fox_torch.Pytorch.handle ~f:(fun () -> f input));
  check (Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) input)
;;

let%test_unit "casts round, truncate and saturate consistently" =
  let input =
    Tensor.of_list
      Float
      [ 1.25; -2.75; 0.; Float.infinity; Float.neg_infinity; Float.nan ]
  in
  check
    input
    ~f:(fun x -> Value.cast x Int64)
    ~expected:(Tensor.of_list Int64 [ 1L; -2L; 0L; Int64.max_value; Int64.min_value; 0L ]);
  check
    input
    ~f:(fun x -> Value.cast x Bool)
    ~expected:(Tensor.of_list Bool [ true; true; false; true; true; true ]);
  check
    (Tensor.of_list Bool [ true; false ])
    ~f:(fun x -> Value.cast x Float32)
    ~expected:(Tensor.of_list Float32 [ 1.s; 0.s ]);
  check
    (Tensor.of_list Float [ 16_777_217.; 3.25 ])
    ~f:(fun x -> Value.cast (Value.cast x Float32) Float)
    ~expected:(Tensor.of_list Float [ 16_777_216.; 3.25 ])
;;

let%test_unit "integer operations preserve all bits and wrap at 64 bits" =
  let data = Tensor.of_list Int64 [ 9_007_199_254_740_993L; Int64.max_value; -1L ] in
  let ones = Value.indices [: 1; 1; 1 :] in
  check
    data
    ~f:(Value.add ones)
    ~expected:(Tensor.of_list Int64 [ 9_007_199_254_740_994L; Int64.min_value; 0L ]);
  check
    data
    ~f:(fun x -> Value.O.((x * x) - x > ones))
    ~expected:(Tensor.of_list Bool [ true; false; true ]);
  check data ~f:(fun x -> Value.max x) ~expected:(Tensor.of_lit Int64 Int64.max_value);
  check
    data
    ~f:(fun x ->
      Value.eq x (Value.maximum x ones) |> fun b -> Value.sum (Value.cast b Int64))
    ~expected:(Tensor.of_lit Int64 2L);
  check
    (Tensor.indices [::])
    ~f:(fun x -> Value.min x)
    ~expected:(Tensor.of_lit Int64 Int64.max_value)
;;

let%test_unit "argmax chooses the first maximum, or the first NaN" =
  let input =
    Tensor.of_list2_exn Float [ [ 1.; 2.; 2. ]; [ 3.; Float.nan; Float.nan ] ]
  in
  check input ~f:(Value.argmax ~dim:(-1)) ~expected:(Tensor.indices [: 1; 1 :]);
  check
    input
    ~f:(Value.argmax ~dim:0 ~keep_dims:true)
    ~expected:(Tensor.of_list2_exn Int64 [ [ 1L; 1L; 1L ] ]);
  check
    (Tensor.of_list Int64 [ 9_007_199_254_740_992L; 9_007_199_254_740_993L ])
    ~f:(Value.argmax ~dim:0)
    ~expected:(Tensor.of_lit Int64 1L);
  assert (Exn.does_raise (fun () -> Tensor.argmax (Tensor.indices [::]) ~dim:0))
;;

let%test_unit "row-specific indexing and transposes accumulate repeated IDs" =
  let data = Tensor.of_list2_exn Float [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let indices = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 2L; 2L ]; [ 1L; 0L ] ]) in
  let f x = Value.take_along_axis x ~dim:(-1) ~indices in
  check data ~f ~expected:(Tensor.of_list2_exn Float [ [ 3.; 3. ]; [ 5.; 4. ] ]);
  check
    data
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (f x)))
    ~expected:(Tensor.of_list2_exn Float [ [ 0.; 0.; 2. ]; [ 1.; 1.; 0. ] ]);
  check
    data
    ~f:(fun x ->
      Value.take_along_axis
        x
        ~dim:0
        ~indices:(Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 1L; 1L ] ])))
    ~expected:(Tensor.of_list2_exn Float [ [ 1.; 5.; 6. ] ])
;;

let%test_unit "only float casts contribute to a gradient" =
  let data = Tensor.of_list Float [ 1.25; 2.75 ] in
  check
    data
    ~f:(fun x ->
      grad' ~x ~f:(fun x ->
        let y = Value.cast x Float32 in
        let disconnected = Value.cast (Value.cast x Int64) Float32 in
        Value.sum Value.O.((y * y) + disconnected)))
    ~expected:(Tensor.of_list Float [ 2.5; 5.5 ])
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
    ~f:(Value.logsumexp ~dim:1 ~keep_dims:true)
    ~expected:(Tensor.of_list2_exn Float [ [ 1000. ]; [ 1000. +. log_two ] ]);
  let infinite =
    Tensor.of_list2_exn
      Float
      [ [ Float.infinity; 0. ]; [ Float.neg_infinity; Float.neg_infinity ] ]
  in
  check
    infinite
    ~f:(Value.logsumexp ~dim:1)
    ~expected:(Tensor.of_list Float [ Float.infinity; Float.neg_infinity ]);
  check
    (Tensor.zeros ~dims:[: 2; 0 :])
    ~f:(Value.logsumexp ~dim:1)
    ~expected:(Tensor.of_list Float [ Float.neg_infinity; Float.neg_infinity ])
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
    ~f:(fun x -> Value.conv1d ~padding:(2, 2) ~stride:2 ~dilation:2 x ~kernel)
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
    ~f:(fun x -> Value.max_pool1d x ~window:6)
    ~expected:(Tensor.zeros ~dims:[: 1; 0; 1 :]);
  assert (Exn.does_raise (fun () -> Tensor.avg_pool1d signal ~stride:0 ~window:2))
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
  check
    image
    ~f:(fun x -> Value.max_pool2d x ~stride:(1, 1) ~window:(2, 2))
    ~expected:(out [ 5.; 6.; 8.; 9. ]);
  check
    image
    ~f:(fun x -> Value.avg_pool2d x ~stride:(1, 1) ~window:(2, 2))
    ~expected:(out [ 3.; 4.; 6.; 7. ])
;;

let%test_unit "zero padding preserves dtype" =
  check
    (Tensor.indices [: 1; 2 :])
    ~f:(fun x -> Value.pad x ~padding:[: 1, 2 :])
    ~expected:(Tensor.indices [: 0; 1; 2; 0; 0 :]);
  check
    (Tensor.of_list Bool [ true ])
    ~f:(fun x -> Value.pad x ~padding:[: 0, 1 :])
    ~expected:(Tensor.of_list Bool [ true; false ]);
  assert (
    Exn.does_raise (fun () -> Tensor.pad (Tensor.indices [: 1 :]) ~padding:[: -1, 1 :]))
;;

let%test_unit "cumulative sums and their transposes handle non-power-of-two lengths" =
  let input = Tensor.of_list Float [ 1.; 2.; 3.; 4.; 5. ] in
  check
    input
    ~f:(Value.cumsum ~dim:(-1))
    ~expected:(Tensor.of_list Float [ 1.; 3.; 6.; 10.; 15. ]);
  check
    input
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (Value.cumsum x ~dim:0)))
    ~expected:(Tensor.of_list Float [ 5.; 4.; 3.; 2.; 1. ]);
  check
    (Tensor.indices [: 1; 2; 3 :])
    ~f:(Value.cumsum ~dim:0)
    ~expected:(Tensor.indices [: 1; 3; 6 :])
;;

let%test_unit "stable argsort places NaNs after numbers, even on non-power-of-two axes" =
  let data = Tensor.of_list Float [ Float.nan; 1.; -2.; 1.; Float.nan ] in
  check
    data
    ~f:(fun x -> Value.argsort x ~dim:(-1))
    ~expected:(Tensor.indices [: 2; 1; 3; 0; 4 :]);
  check
    data
    ~f:(fun x -> Value.argsort x ~dim:0 ~descending:true)
    ~expected:(Tensor.indices [: 0; 4; 1; 3; 2 :]);
  check
    data
    ~f:(fun x -> Value.sort x ~dim:0)
    ~expected:(Tensor.of_list Float [ -2.; 1.; 1.; Float.nan; Float.nan ]);
  check
    (Tensor.indices [::])
    ~f:(fun x -> Value.argsort x ~dim:0)
    ~expected:(Tensor.indices [::]);
  check
    (Tensor.of_list2_exn Int64 [ [ 2L; 1L ]; [ 4L; 2L ]; [ 1L; 2L ] ])
    ~f:(fun x -> Value.sort x ~dim:0)
    ~expected:(Tensor.of_list2_exn Int64 [ [ 1L; 1L ]; [ 2L; 2L ]; [ 4L; 2L ] ])
;;

let%test_unit "top_k returns descending values and stable IDs, and transposes by \
               scattering"
  =
  let data = Tensor.of_list Float [ 1.; 3.; 1.; 2.; 2. ] in
  check
    data
    ~f:(fun x -> fst (Value.top_k x ~k:2))
    ~expected:(Tensor.of_list Float [ 3.; 2. ]);
  check data ~f:(fun x -> snd (Value.top_k x ~k:2)) ~expected:(Tensor.indices [: 1; 3 :]);
  check
    data
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (fst (Value.top_k x ~k:2))))
    ~expected:(Tensor.of_list Float [ 0.; 1.; 0.; 1.; 0. ]);
  assert (Exn.does_raise (fun () -> Tensor.top_k data ~k:6))
;;

let%test_unit "bfloat16 rounds ties to even and matmul keeps Float32 gradients" =
  let input = Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ] in
  let rounded = Tensor.of_list Float32 [ 1.s; 1.015625s ] in
  check input ~f:Value.round_bf16 ~expected:rounded;
  let rhs = Value.of_tensor input in
  check
    input
    ~f:(fun x -> Value.matmul_bf16 x rhs)
    ~expected:(Tensor.of_lit Float32 2.031494140625s);
  check
    input
    ~f:(fun x -> grad' ~x ~f:(fun x -> Value.matmul_bf16 x rhs))
    ~expected:rounded;
  assert (Exn.does_raise (fun () -> Tensor.round_bf16 (Tensor.of_lit Float 1.)))
;;

let%test_unit "bfloat16 casts, matmul and reverse mode keep stored precision" =
  let vector xs = Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float) in
  let stored = vector [ 1.; 1.015625 ] in
  check
    (Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ])
    ~f:(fun x -> Value.cast x Bfloat16)
    ~expected:stored;
  check
    stored
    ~f:(fun x -> Value.cast x Float32)
    ~expected:(Tensor.of_list Float32 [ 1.s; 1.015625s ]);
  let dot x = Value.matmul x x in
  check stored ~f:dot ~expected:(Tensor.of_lit Bfloat16 (Bfloat16.of_float 2.03125));
  check stored ~f:(fun x -> grad' ~x ~f:dot) ~expected:(vector [ 2.; 2.03125 ]);
  (* The low bits would disappear if accumulation or output rounded to Bfloat16. *)
  let wide_dot x = Value.matmul_bf16 x x in
  check stored ~f:wide_dot ~expected:(Tensor.of_lit Float32 2.031494140625s);
  check stored ~f:(fun x -> grad' ~x ~f:wide_dot) ~expected:(vector [ 2.; 2.03125 ]);
  check
    (Tensor.of_list Float32 [ 1.00390625s; 1.01171875s ])
    ~f:(fun x -> grad' ~x ~f:(fun x -> wide_dot (Value.cast x Bfloat16)))
    ~expected:(Tensor.of_list Float32 [ 2.s; 2.03125s ]);
  assert (
    Exn.does_raise (fun () -> Tensor.matmul_bf16 stored (Tensor.cast stored Float32)))
;;
