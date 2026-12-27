open! Core
open! Fox_core
open! Expect_test_helpers_core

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
    (Tensor.of_list Float [ 16_777_217.; 3.25 ])
    ~f:(fun x -> Value.cast (Value.cast x Float32) Float);
  [%expect {| (Tensor (16777216 3.25) (dims (2)) (type_ Float)) |}]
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
