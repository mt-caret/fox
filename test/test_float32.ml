open! Core
open! Fox_core

let scalar x = Tensor.of_lit Float32 x
let vector xs = Tensor.of_list Float32 xs
let matrix rows = Tensor.of_list2_exn Float32 rows

let%test_unit "float32 storage rounds values without changing the float64 default" =
  let x = 1. +. (2. ** -25.) in
  let single = Value.of_float ~type_:Float32 x in
  let double = Value.of_float x in
  [%test_eq: float] (Value.to_float_exn single) 1.;
  [%test_eq: float] (Value.to_float_exn double) x;
  let t = Value.to_typed_tensor_exn Float32 single in
  [%test_eq: Float32.t] (Tensor.Typed.item t) 1.0s;
  let storage = Tensor.Private.to_float32_bigarray t in
  [%test_eq: float] (Bigarray.Genarray.get storage [||]) 1.;
  assert (Exn.does_raise (fun () -> Value.to_float32_exn double));
  assert (Exn.does_raise (fun () -> Value.to_typed_tensor_exn Float single));
  assert (Exn.does_raise (fun () -> Value.to_typed_tensor_exn Float32 double));
  let a = Value.to_tensor_exn single in
  let b = Value.to_tensor_exn double in
  assert (Exn.does_raise (fun () -> Tensor.to_typed_exn Float a));
  assert (Exn.does_raise (fun () -> Tensor.item_exn Float32 b));
  assert (Exn.does_raise (fun () -> Tensor.get_exn Float a [::]));
  assert (not (Tensor.allclose (scalar 1.0s) (Tensor.of_lit Float 1.)))
;;

let%test_unit "typed float32 accessors and arithmetic preserve adjacent values" =
  let x = Float32.one_ulp `Up 1.0s in
  (* Exercise row-major offsets from scalar through higher-rank storage. *)
  for rank = 0 to 4 do
    let dims = Iarray.init rank ~f:(fun i -> i + 2) in
    let index = Iarray.map dims ~f:Int.pred in
    let values = Tensor.Typed.create Float32 ~dims 1.0s in
    Tensor.Typed.set values index x;
    [%test_eq: Float32.t] (Tensor.Typed.get values index) x;
    [%test_eq: Float32.t] (Tensor.get_exn Float32 (Tensor.of_typed values) index) x;
    let difference =
      Tensor.Typed.map Float32 values ~f:(fun y -> Float32.sub y 1.0s)
      |> Tensor.of_typed
      |> Tensor.sum
    in
    [%test_eq: Float32.t] (Tensor.item_exn Float32 difference) Float32.epsilon_float
  done;
  let scalar = Value.of_float32 x in
  [%test_eq: Float32.t] (Value.to_float32_exn scalar) x;
  [%test_eq: float] (Value.to_float_exn scalar) (Float32.to_float x)
;;

let%test_unit "native float32 rounds (2^24 + 1) before subtraction on every backend" =
  let x = Value.of_float32 16_777_216.0s in
  let f x = Value.O.(x + Value.of_float32 1.0s - x) in
  let check y = [%test_eq: Float32.t] (Value.to_float32_exn y) 0.0s in
  check (eval ~f:(fun () -> f x));
  check (Fox_torch.Pytorch.handle ~f:(fun () -> f x));
  let run = Staged.unstage (Fox_jit.jit' ~f ()) in
  let y = run x in
  check y;
  Fox_jit.release y
;;

let%test_unit "float32 initializers and backend scalar constants preserve precision" =
  let sample type_ =
    Tensor.normal ~type_ ~dims:[: 3 :] ~rng:(Splittable_random.of_int 1) ()
  in
  let expected =
    sample Float
    |> Tensor.to_typed_exn Float
    |> Tensor.Typed.map Float32 ~f:Float32.of_float
    |> Tensor.of_typed
  in
  assert (Tensor.allclose (sample Float32) expected);
  let x = scalar 16_777_216.0s in
  let eager = Tensor.add x (Tensor.scalar_like x 1.) in
  let module Torch = Fox_torch.Pytorch in
  let y = Torch.of_tensor x in
  let torch = Torch.Backend.(add y (scalar_like y 1.)) |> Torch.to_tensor in
  [%test_eq: Float32.t] (Tensor.item_exn Float32 eager) 16_777_216.0s;
  [%test_eq: Float32.t] (Tensor.item_exn Float32 torch) 16_777_216.0s
;;

let%test_unit "eager accumulators round intermediate sums to float32" =
  (* Adding one at 2^24 rounds back to 2^24. Accumulating in float64 and only rounding the
     final result would incorrectly produce one. *)
  let x = vector [ 16_777_216.0s; 1.0s; -16_777_216.0s ] in
  let sum = Tensor.sum x in
  let dot = Tensor.matmul x (vector [ 1.0s; 1.0s; 1.0s ]) in
  let scatter =
    Tensor.scatter_add x ~dim:0 ~indices:(Tensor.indices [: 0; 0; 0 :]) ~size:1
  in
  [%test_eq: Float32.t] (Tensor.item_exn Float32 sum) 0.0s;
  [%test_eq: Float32.t] (Tensor.item_exn Float32 dot) 0.0s;
  [%test_eq: Float32.t] (Tensor.get_exn Float32 scatter [: 0 :]) 0.0s
;;

let%test_unit "operations and tangents reject mixed precisions" =
  let single = Tensor.Typed.of_list2_exn Float32 [ [ 1.0s ] ] in
  let double = Tensor.Typed.of_list2_exn Float [ [ 1. ] ] in
  assert (
    Exn.does_raise (fun () ->
      Tensor.Typed.map2 Float single double ~f:(fun a b -> Float32.to_float a +. b)));
  let a = Value.of_typed_tensor single in
  let b = Value.of_typed_tensor double in
  let mask = Tensor.of_lit Bool true |> Value.of_tensor in
  List.iter
    [ Value.add
    ; Value.gt
    ; Value.matmul ~precision:`Highest
    ; (fun on_true on_false -> Value.select ~mask ~on_true ~on_false)
    ; (fun x y -> Value.concat [ x; y ] ~dim:0)
    ]
    ~f:(fun op ->
      let f x = op x b in
      assert (Exn.does_raise (fun () -> eval ~f:(fun () -> f a)));
      assert (Exn.does_raise (fun () -> Fox_torch.Pytorch.handle ~f:(fun () -> f a)));
      let run = Staged.unstage (Fox_jit.jit' ~f ()) in
      assert (Exn.does_raise (fun () -> run a)));
  eval ~f:(fun () ->
    assert (Exn.does_raise (fun () -> jvp' ~f:Fn.id ~primal:a ~tangent:b));
    let _, pullback = vjp' ~f:Fn.id ~primal:a in
    assert (Exn.does_raise (fun () -> pullback b)))
;;

let check_pair ~f ~input (expected1, expected2) =
  let x = Value.of_tensor input in
  let run = Staged.unstage (Fox_jit.jit (module Value) (module Value.Tuple2) ~f ()) in
  let check backend expected value =
    let actual = Value.to_tensor_exn value in
    if not (Tensor.allclose ~equal_nan:true expected actual)
    then
      raise_s
        [%message
          (backend : string)
            (expected : Tensor.With_shape.t)
            (actual : Tensor.With_shape.t)]
  in
  let check_both backend (a, b) =
    check backend expected1 a;
    check backend expected2 b
  in
  check_both "eager" (eval ~f:(fun () -> f x));
  check_both "Torch" (Fox_torch.Pytorch.handle ~f:(fun () -> f x));
  check_both "JIT" (run x)
;;

let%test_unit "float32 extrema preserve the empty identities and propagate NaNs" =
  let f x = Value.min x, Value.max x in
  check_pair ~f ~input:(vector []) (scalar Float32.infinity, scalar Float32.neg_infinity);
  let nan = scalar Float32.nan in
  check_pair ~f ~input:(vector [ 1.0s; Float32.nan ]) (nan, nan)
;;

let%test_unit "derivative and JVP keep unit tangents and captured constants in float32" =
  let f x =
    let one = Value.scalar_like x 1. in
    Value.sigmoid Value.O.(Value.sqrt (x + one) - one)
  in
  let derivatives x =
    let _, tangent = jvp' ~f ~primal:x ~tangent:(Value.of_float32 2.0s) in
    derivative ~f ~x, tangent
  in
  check_pair ~f:derivatives ~input:(scalar 0.0s) (scalar 0.125s, scalar 0.25s)
;;

let%test_unit "the derivative of division can be finite when the quotient overflows" =
  let check type_ numerator =
    let input = Tensor.of_float ~type_ numerator in
    let f x = Value.div x (Value.scalar_like x 1e-10) in
    let derivatives x = derivative ~f ~x, grad' ~f ~x in
    let expected = Tensor.of_float ~type_ 1e10 in
    check_pair ~f:derivatives ~input (expected, expected)
  in
  check Float 1e300;
  check Float32 1e35
;;

let%test_unit "the two terms of the derivative of x / x cancel at small inputs" =
  let check type_ x =
    let f x = Value.div x x in
    let derivatives x = derivative ~f ~x, grad' ~f ~x in
    let zero = Tensor.of_float ~type_ 0. in
    check_pair ~f:derivatives ~input:(Tensor.of_float ~type_ x) (zero, zero)
  in
  check Float 1e-18;
  check Float32 1e-7
;;

let%test_unit "a division JVP can mix finite and overflowing quotients" =
  let vector xs = Tensor.of_list Float xs in
  let value xs = Value.of_tensor (vector xs) in
  let f x =
    jvp
      (module Value.Tuple2)
      (module Value)
      ~f:(fun (a, b) -> Value.div a b)
      ~primals:(x, value [ 1e-10; 1e-18 ])
      ~tangents:(value [ 1.; 1. ], value [ 0.; 1. ])
  in
  check_pair
    ~f
    ~input:(vector [ 1e300; 1e-18 ])
    (vector [ Float.infinity; 1. ], vector [ 1e10; 0. ])
;;

let%test_unit "division derivatives avoid overflow and underflow in squared divisors" =
  let check type_ exponent =
    let input = Tensor.of_float ~type_ (2. ** exponent) in
    let b = Value.of_tensor input in
    let check_partial f sign =
      (* At x = b, the partials of x/b and b/x are 1/b and -1/b. Rescale before comparing
         so a tiny nonzero derivative cannot pass as zero. *)
      let derivatives x = Value.mul b (derivative ~f ~x), Value.mul b (grad' ~f ~x) in
      let expected = Tensor.of_float ~type_ sign in
      check_pair ~f:derivatives ~input (expected, expected)
    in
    check_partial (fun x -> Value.div x b) 1.;
    check_partial (fun x -> Value.div b x) (-1.)
  in
  List.iter [ -80.; 80. ] ~f:(check Float32);
  List.iter [ -600.; 600. ] ~f:(check Float)
;;

let%test_unit "unary derivatives preserve empty axes" =
  List.iter
    [ matrix [ []; [] ]; Tensor.of_list2_exn Float [ []; [] ] ]
    ~f:(fun input ->
      List.iter [ Value.sqrt; Value.sigmoid ] ~f:(fun f ->
        let derivatives x =
          let _, tangent = jvp' ~f ~primal:x ~tangent:x in
          tangent, grad' ~x ~f:(fun x -> Value.sum (f x))
        in
        check_pair ~f:derivatives ~input (input, input)))
;;

let%test_unit "second derivatives of a quotient in forward and reverse mode" =
  let check f input expected =
    let second x = nth_order_derivative ~n:2 ~f ~x, grad' ~x ~f:(fun x -> grad' ~x ~f) in
    check_pair ~f:second ~input (expected, expected)
  in
  let f x =
    let one = Value.scalar_like x 1. in
    Value.O.(Value.exp x * Value.sigmoid x / Value.sqrt (one + x))
  in
  check f (scalar 0.0s) (scalar 0.625s);
  check f (Tensor.of_lit Float 0.) (Tensor.of_lit Float 0.625);
  (* Squaring the input is finite, but the division overflows. *)
  let overflowing x = Value.div (Value.mul x x) (Value.of_float 1e-10) in
  check overflowing (Tensor.of_lit Float 1e150) (Tensor.of_lit Float 2e10)
;;

let check_gradient ~f ~input ~loss ~gradient =
  check_pair ~f:(fun x -> grad_and_value' ~f ~x) ~input (scalar loss, gradient)
;;

let%test_unit "float32 linearization and gradient agree with a central difference" =
  let x = vector [ 0.125s; -0.75s; 1.25s ] |> Value.of_tensor in
  let direction = vector [ 0.5s; -1.0s; 0.25s ] |> Value.of_tensor in
  let f x = Value.std ~correction:false (Value.sin x) in
  eval ~f:(fun () ->
    let _, linear = linearize' ~primals:x ~f in
    let forward = linear direction in
    let reverse = Value.matmul (grad' ~x ~f) direction in
    let step h = Value.add x (Value.scale direction h) |> f |> Value.to_float_exn in
    (* A power of two keeps the small perturbations exactly representable. *)
    let h = 1. /. 512. in
    let numerical = (step h -. step (-.h)) /. (2. *. h) in
    List.iter [ forward; reverse ] ~f:(fun derivative ->
      [%test_eq: Type.Packed.t] (Value.type_ derivative) (T Float32);
      let actual = Value.to_float_exn derivative in
      if not Float.(abs (numerical - actual) < 1e-4)
      then raise_s [%message (numerical : float) (actual : float)]))
;;

let%test_unit "matmul and repeated gathers accumulate a float32 gradient" =
  let weights = matrix [ [ 1.0s; 1.0s ]; [ 1.0s; -1.0s ] ] |> Value.of_tensor in
  let f x =
    let rows = Value.gather x ~dim:0 ~indices:(Value.indices [: 2; 0; 2 :]) in
    let scores = Value.matmul rows weights |> Value.max ~dims:(`Just [ 1 ]) in
    Value.mean (Value.scale scores 3.)
  in
  check_gradient
    ~f
    ~input:(matrix [ [ 1.0s; 2.0s ]; [ 0.0s; 1.0s ]; [ 1.0s; -1.0s ] ])
    ~loss:7.0s
    ~gradient:(matrix [ [ 1.0s; 1.0s ]; [ 0.0s; 0.0s ]; [ 2.0s; -2.0s ] ])
;;

let%test_unit "stable softmax with tied maxima pads the slice cotangent in float32" =
  let f x = Value.softmax x ~dim:0 |> Value.slice ~dim:0 ~start:0 ~stop:1 |> Value.sum in
  check_gradient
    ~f
    ~input:(vector [ 1000.0s; 1000.0s; -1000.0s ])
    ~loss:0.5s
    ~gradient:(vector [ 0.25s; -0.25s; 0.0s ])
;;

let%test_unit "float32 select, variance and constant pullbacks" =
  let input = vector [ -1.0s; 3.0s ] in
  let f x =
    let neg = Value.neg x in
    Value.select ~mask:(Value.gt x neg) ~on_true:x ~on_false:neg
    |> Value.var ~correction:false
  in
  check_gradient ~f ~input ~loss:1.0s ~gradient:(vector [ 1.0s; 1.0s ]);
  check_gradient
    ~f:(fun _ -> Value.of_float32 5.0s)
    ~input
    ~loss:5.0s
    ~gradient:(vector [ 0.0s; 0.0s ]);
  check_gradient
    ~f:(fun x -> Value.sum (Value.maximum x x))
    ~input:(vector [])
    ~loss:0.0s
    ~gradient:(vector [])
;;

let%expect_test "JIT reuses separate float32 and float64 executables" =
  let f x = Value.add x (Value.scalar_like x 1.) in
  let run = Staged.unstage (Fox_jit.jit' ~print_hlo:true ~f ()) in
  let step type_ x =
    let x = Value.of_float ~type_ x in
    let y = run x in
    [%test_eq: Type.Packed.t] (Value.type_ y) (Value.type_ x);
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    compilations, Value.to_float_exn y
  in
  let first = step Float32 16_777_216. in
  let second = step Float 16_777_216. in
  let third = step Float32 2. in
  let fourth = step Float 3. in
  print_s [%sexp ([ first; second; third; fourth ] : (int * float) list)];
  [%expect {| ((1 16777216) (1 16777217) (0 3) (0 4)) |}]
;;
