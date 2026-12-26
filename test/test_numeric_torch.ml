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
