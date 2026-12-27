open! Core
open! Fox_core

(* Finite-difference gradient checks: compare the analytic reverse-mode gradient ([grad'],
   run on the eager backend) against a central-difference numerical gradient. This
   validates the vjp transpose rules independently of the forward-mode jvp rules. *)

let numerical_grad ?(h = 1e-4) ~f x =
  let xt = Value.to_typed_tensor_exn Float x in
  let dims = Tensor.Typed.dims xt in
  Tensor.init Float ~dims ~f:(fun index ->
    let f_at delta =
      let xt' =
        Tensor.Typed.mapi Float xt ~f:(fun i v ->
          if [%equal: int iarray] i index then v +. delta else v)
      in
      eval ~f:(fun () -> f (Value.of_typed_tensor xt')) |> Value.to_float_exn
    in
    (f_at h -. f_at (-.h)) /. (2. *. h))
;;

let max_abs_diff a b =
  let flat t = Tensor.reshape t ~dims:[: Tensor.length t :] in
  let a = flat a
  and b = flat b in
  List.init (Tensor.length a) ~f:(fun i ->
    Float.abs (Tensor.get_exn Float a [: i :] -. Tensor.get_exn Float b [: i :]))
  |> List.max_elt ~compare:Float.compare
  |> Option.value ~default:0.
;;

let close ~atol ~rtol a b =
  [%equal: int iarray] (Tensor.dims a) (Tensor.dims b)
  &&
  let flat t = Tensor.reshape t ~dims:[: Tensor.length t :] in
  let a = flat a
  and b = flat b in
  List.for_all
    (List.init (Tensor.length a) ~f:Fn.id)
    ~f:(fun i ->
      let x = Tensor.get_exn Float a [: i :] in
      let y = Tensor.get_exn Float b [: i :] in
      Float.( <= ) (Float.abs (x -. y)) (atol +. (rtol *. Float.abs y)))
;;

(* Prints the name and whether analytic == numerical. On mismatch (or a raised exception),
   prints the offending values so the diff says what broke. *)
let check ~name ~f x =
  match
    Or_error.try_with (fun () ->
      let analytic = eval ~f:(fun () -> grad' ~f ~x) |> Value.to_tensor_exn in
      let numerical = numerical_grad ~f x in
      analytic, numerical)
  with
  | Error e ->
    print_s [%message name ~grad_check:"RAISED" ~error:(Error.to_string_hum e : string)]
  | Ok (analytic, numerical) ->
    let ok = close ~atol:1e-3 ~rtol:1e-2 analytic numerical in
    print_s [%message name (ok : bool)];
    if not ok
    then
      print_s
        [%message
          "  mismatch"
            (analytic : Tensor.t)
            (numerical : Tensor.t)
            ~max_abs_diff:(max_abs_diff analytic numerical : float)]
;;

let vec l = Value.of_tensor (Tensor.of_list Float l)
let mat l = Value.of_tensor (Tensor.of_list2_exn Float l)
let m23 = mat [ [ 0.5; -0.3; 1.2 ]; [ 0.7; 0.9; -0.4 ] ]
let m32 = mat [ [ 0.5; -0.3 ]; [ 1.2; 0.7 ]; [ 0.9; -0.4 ] ]
let v3 = vec [ 0.5; -0.3; 1.2 ]
let sum = Value.sum ~keep_dims:false

let%expect_test "finite-difference gradient checks: indexing" =
  check
    ~name:"interior slice"
    ~f:(fun x ->
      let y = Value.slice x ~dim:(-1) ~start:1 ~stop:2 in
      sum Value.O.(y * y))
    m23;
  [%expect {| ("interior slice" (ok true)) |}];
  check
    ~name:"concat with repeated input and constant"
    ~f:(fun x ->
      let y = Value.concat [ x; vec [ 0.4 ]; x ] ~dim:0 in
      sum Value.O.(y * vec [ 1.; 2.; 3.; 4.; 5.; 6.; 7. ]))
    v3;
  [%expect {| ("concat with repeated input and constant" (ok true)) |}];
  check
    ~name:"reordered and repeated gather"
    ~f:(fun x ->
      sum Value.O.(Value.gather x ~dim:1 ~indices:(Value.indices [: 2; 0; 2 :]) * m23))
    m23;
  [%expect {| ("reordered and repeated gather" (ok true)) |}];
  check
    ~name:"scatter-add"
    ~f:(fun x ->
      let y = Value.scatter_add x ~dim:0 ~indices:(Value.indices [: 1; 0; 1 :]) ~size:2 in
      sum Value.O.(y * y))
    m32;
  [%expect {| (scatter-add (ok true)) |}];
  let scalar = Value.of_tensor (Tensor.of_lit Int64 1L) in
  check
    ~name:"scalar gather"
    ~f:(fun x -> sum Value.O.(Value.gather x ~dim:(-2) ~indices:scalar * v3))
    m23;
  [%expect {| ("scalar gather" (ok true)) |}];
  check
    ~name:"scalar scatter-add"
    ~f:(fun x ->
      sum Value.O.(Value.scatter_add x ~dim:(-2) ~indices:scalar ~size:2 * m23))
    v3;
  [%expect {| ("scalar scatter-add" (ok true)) |}];
  let indices =
    Tensor.of_list2_exn Int64 [ [ 2L; 0L; 2L ]; [ 2L; 1L; 0L ] ] |> Value.of_tensor
  in
  check
    ~name:"take along axis"
    ~f:(fun x -> sum Value.O.(Value.take_along_axis x ~dim:(-1) ~indices * m23))
    m23;
  [%expect {| ("take along axis" (ok true)) |}];
  check
    ~name:"scatter-add along axis"
    ~f:(fun x ->
      sum Value.O.(Value.scatter_add_along_axis x ~dim:1 ~indices ~size:3 * m23))
    m23;
  [%expect {| ("scatter-add along axis" (ok true)) |}];
  check
    ~name:"matrix gather"
    ~f:(fun x -> sum Value.O.(Value.gather x ~dim:(-1) ~indices * m23))
    v3;
  [%expect {| ("matrix gather" (ok true)) |}];
  check
    ~name:"matrix scatter-add"
    ~f:(fun x -> sum Value.O.(Value.scatter_add x ~dim:(-1) ~indices ~size:3 * v3))
    m23;
  [%expect {| ("matrix scatter-add" (ok true)) |}]
;;

let%expect_test "finite-difference gradient checks: unary ops" =
  check ~name:"neg" ~f:(fun x -> sum (Value.neg x)) v3;
  [%expect {| (neg (ok true)) |}];
  check ~name:"sin" ~f:(fun x -> sum (Value.sin x)) v3;
  [%expect {| (sin (ok true)) |}];
  check ~name:"cos" ~f:(fun x -> sum (Value.cos x)) v3;
  [%expect {| (cos (ok true)) |}];
  check ~name:"exp" ~f:(fun x -> sum (Value.exp x)) v3;
  [%expect {| (exp (ok true)) |}];
  check ~name:"sqrt" ~f:(fun x -> sum (Value.sqrt x)) (vec [ 0.5; 1.0; 2.0 ]);
  [%expect {| (sqrt (ok true)) |}];
  check ~name:"log" ~f:(fun x -> sum (Value.log x)) (vec [ 0.5; 1.0; 2.0 ]);
  [%expect {| (log (ok true)) |}];
  check ~name:"sigmoid" ~f:(fun x -> sum (Value.sigmoid x)) v3;
  [%expect {| (sigmoid (ok true)) |}]
;;

let%expect_test "finite-difference gradient checks: binary ops with constants" =
  check ~name:"x + c" ~f:(fun x -> sum Value.O.(x + v3)) v3;
  [%expect {| ("x + c" (ok true)) |}];
  check ~name:"x - c" ~f:(fun x -> sum Value.O.(x - v3)) v3;
  [%expect {| ("x - c" (ok true)) |}];
  check ~name:"c - x" ~f:(fun x -> sum Value.O.(v3 - x)) v3;
  [%expect {| ("c - x" (ok true)) |}];
  check ~name:"x * c" ~f:(fun x -> sum Value.O.(x * v3)) v3;
  [%expect {| ("x * c" (ok true)) |}];
  check ~name:"x / c" ~f:(fun x -> sum Value.O.(x / v3)) v3;
  [%expect {| ("x / c" (ok true)) |}];
  check ~name:"c / x" ~f:(fun x -> sum Value.O.(v3 / x)) (vec [ 0.5; 1.0; 2.0 ]);
  [%expect {| ("c / x" (ok true)) |}];
  check ~name:"x * x" ~f:(fun x -> sum Value.O.(x * x)) v3;
  [%expect {| ("x * x" (ok true)) |}];
  check ~name:"x / x" ~f:(fun x -> sum Value.O.(x / x)) v3;
  [%expect {| ("x / x" (ok true)) |}]
;;

let%expect_test "finite-difference gradients of select, extrema and softmax" =
  let other = vec [ 0.; 0.; 2. ] in
  check
    ~name:"select"
    ~f:(fun x ->
      sum (Value.select ~mask:(Value.gt x other) ~on_true:x ~on_false:Value.O.(x * x)))
    v3;
  [%expect {| (select (ok true)) |}];
  check ~name:"maximum" ~f:(fun x -> sum (Value.maximum x other)) v3;
  [%expect {| (maximum (ok true)) |}];
  check ~name:"minimum" ~f:(fun x -> sum (Value.minimum other x)) v3;
  [%expect {| (minimum (ok true)) |}];
  check ~name:"max" ~f:(fun x -> Value.max x) m23;
  [%expect {| (max (ok true)) |}];
  check ~name:"min axis -1" ~f:(fun x -> sum (Value.min x ~dims:(`Just [ -1 ]))) m23;
  [%expect {| ("min axis -1" (ok true)) |}];
  check
    ~name:"max keep dims"
    ~f:(fun x -> sum (Value.max x ~dims:(`Just [ 0 ]) ~keep_dims:true))
    m23;
  [%expect {| ("max keep dims" (ok true)) |}];
  (* A weighted sum has a nonzero gradient, unlike the sum of probabilities. *)
  check
    ~name:"weighted softmax"
    ~f:(fun x -> sum Value.O.(Value.softmax ~dim:(-1) x * m23))
    (mat [ [ 1000.; 1001.; 999. ]; [ -1000.; -1000.; -1001. ] ]);
  [%expect {| ("weighted softmax" (ok true)) |}]
;;

let%expect_test "finite-difference gradient checks: compositions" =
  check ~name:"sum (sin (x*x))" ~f:(fun x -> sum (Value.sin Value.O.(x * x))) v3;
  [%expect {| ("sum (sin (x*x))" (ok true)) |}];
  check ~name:"sum (exp (sin x))" ~f:(fun x -> sum (Value.exp (Value.sin x))) v3;
  [%expect {| ("sum (exp (sin x))" (ok true)) |}];
  check
    ~name:"sum (log (x*x + c))"
    ~f:(fun x -> sum (Value.log Value.O.((x * x) + v3)))
    (vec [ 0.5; 1.0; 2.0 ]);
  [%expect {| ("sum (log (x*x + c))" (ok true)) |}];
  check ~name:"sum (sigmoid (x + x))" ~f:(fun x -> sum (Value.sigmoid Value.O.(x + x))) v3;
  [%expect {| ("sum (sigmoid (x + x))" (ok true)) |}]
;;

let%expect_test "finite-difference gradient checks: structural ops" =
  check ~name:"sum all" ~f:(fun x -> sum x) m23;
  [%expect {| ("sum all" (ok true)) |}];
  check
    ~name:"sum dims=[0] keep=false"
    ~f:(fun x -> sum (Value.sum x ~dims:(`Just [ 0 ]) ~keep_dims:false))
    m23;
  [%expect {| ("sum dims=[0] keep=false" (ok true)) |}];
  check
    ~name:"sum dims=[1] keep=false"
    ~f:(fun x -> sum (Value.sum x ~dims:(`Just [ 1 ]) ~keep_dims:false))
    m23;
  [%expect {| ("sum dims=[1] keep=false" (ok true)) |}];
  check
    ~name:"sum dims=[0] keep=true"
    ~f:(fun x -> sum (Value.sum x ~dims:(`Just [ 0 ]) ~keep_dims:true))
    m23;
  [%expect {| ("sum dims=[0] keep=true" (ok true)) |}];
  check ~name:"transpose" ~f:(fun x -> sum (Value.transpose x)) m23;
  [%expect {| (transpose (ok true)) |}];
  check ~name:"sum(transpose * c)" ~f:(fun x -> sum Value.O.(Value.transpose x * m32)) m23;
  [%expect {| ("sum(transpose * c)" (ok true)) |}];
  check ~name:"reshape" ~f:(fun x -> sum (Value.reshape x ~dims:[: 6 :])) m23;
  [%expect {| (reshape (ok true)) |}];
  check
    ~name:"broadcast [3]->[2,3]"
    ~f:(fun x -> sum (Value.broadcast x ~dims:[: 2; 3 :]))
    v3;
  [%expect {| ("broadcast [3]->[2,3]" (ok true)) |}];
  check
    ~name:"broadcast [1,3]->[2,3]"
    ~f:(fun x -> sum (Value.broadcast x ~dims:[: 2; 3 :]))
    (mat [ [ 0.5; -0.3; 1.2 ] ]);
  [%expect {| ("broadcast [1,3]->[2,3]" (ok true)) |}];
  check ~name:"matmul x@c (x=[2,3])" ~f:(fun x -> sum (Value.matmul x m32)) m23;
  [%expect {| ("matmul x@c (x=[2,3])" (ok true)) |}];
  check ~name:"matmul c@x (x=[3,2])" ~f:(fun x -> sum (Value.matmul m23 x)) m32;
  [%expect {| ("matmul c@x (x=[3,2])" (ok true)) |}];
  (* matmul against a rank-1 (vector) operand: the matrix is the differentiated variable,
     so the transpose rule must form an outer product rather than transpose the vector. *)
  check
    ~name:"matmul x[2,3]@vec[3] (matrix var)"
    ~f:(fun x -> sum (Value.matmul x v3))
    m23;
  [%expect {| ("matmul x[2,3]@vec[3] (matrix var)" (ok true)) |}];
  check ~name:"matmul c[2,3]@v[3] (vector var)" ~f:(fun v -> sum (Value.matmul m23 v)) v3;
  [%expect {| ("matmul c[2,3]@v[3] (vector var)" (ok true)) |}];
  check ~name:"mean" ~f:(fun x -> Value.mean x) m23;
  [%expect {| (mean (ok true)) |}]
;;

let%expect_test "finite differences for a non-self-inverse permutation" =
  let rng = Splittable_random.of_int 0 in
  let sample dims = Tensor.normal ~dims ~rng () |> Value.of_tensor in
  let weights = sample [: 3; 4; 2 :] in
  check
    ~name:"permute"
    ~f:(fun x -> sum Value.O.(Value.permute x ~axes:[: 1; 2; 0 :] * weights))
    (sample [: 2; 3; 4 :]);
  [%expect {| (permute (ok true)) |}]
;;

let%expect_test "finite differences through batched attention with repeated keys" =
  let rng = Splittable_random.of_int 1 in
  let sample () = Tensor.normal ~dims:[: 2; 3; 2 :] ~rng () |> Value.of_tensor in
  let weights = sample () in
  let f x =
    let keys = Value.gather x ~dim:1 ~indices:(Value.indices [: 2; 0; 2 :]) in
    let scores = Value.matmul x (Value.transpose keys) in
    let attended = Value.matmul (Value.softmax scores ~dim:2) keys in
    sum Value.O.(attended * weights)
  in
  check ~name:"attention" ~f (sample ());
  [%expect {| (attention (ok true)) |}]
;;

let%expect_test "finite differences for both matmul operands" =
  let rng = Splittable_random.of_int 0 in
  let sample dims = Tensor.normal ~dims ~rng () |> Value.of_tensor in
  let test name lhs rhs output =
    let a = sample lhs
    and b = sample rhs
    and weights = sample output in
    let loss a b = sum Value.O.(Value.matmul a b * weights) in
    check ~name:[%string "%{name} lhs"] ~f:(fun x -> loss x b) a;
    check ~name:[%string "%{name} rhs"] ~f:(loss a) b
  in
  test "dot" [: 3 :] [: 3 :] [::];
  [%expect {|
    ("dot lhs" (ok true))
    ("dot rhs" (ok true))
    |}];
  test "vector-matrix" [: 3 :] [: 3; 2 :] [: 2 :];
  [%expect
    {|
    ("vector-matrix lhs" (ok true))
    ("vector-matrix rhs" (ok true))
    |}];
  test "batched-vector" [: 2; 3; 4 :] [: 4 :] [: 2; 3 :];
  [%expect
    {|
    ("batched-vector lhs" (ok true))
    ("batched-vector rhs" (ok true))
    |}];
  test "vector-batched" [: 3 :] [: 2; 3; 4 :] [: 2; 4 :];
  [%expect
    {|
    ("vector-batched lhs" (ok true))
    ("vector-batched rhs" (ok true))
    |}];
  test "matching" [: 2; 3; 4 :] [: 2; 4; 2 :] [: 2; 3; 2 :];
  [%expect {|
    ("matching lhs" (ok true))
    ("matching rhs" (ok true))
    |}];
  test "missing batch" [: 3; 4 :] [: 2; 4; 2 :] [: 2; 3; 2 :];
  [%expect
    {|
    ("missing batch lhs" (ok true))
    ("missing batch rhs" (ok true))
    |}];
  test "padded singleton" [: 2; 3; 2; 4 :] [: 1; 4; 2 :] [: 2; 3; 2; 2 :];
  [%expect
    {|
    ("padded singleton lhs" (ok true))
    ("padded singleton rhs" (ok true))
    |}];
  test "crossed" [: 2; 1; 2; 3 :] [: 1; 3; 3; 2 :] [: 2; 3; 2; 2 :];
  [%expect {|
    ("crossed lhs" (ok true))
    ("crossed rhs" (ok true))
    |}]
;;

let%expect_test "finite-difference gradient checks for activations and log reductions" =
  let check_activation name f = check ~name ~f:(fun x -> sum (f x)) m23 in
  check_activation "gelu" Value.gelu;
  [%expect {| (gelu (ok true)) |}];
  check_activation "silu" Value.silu;
  [%expect {| (silu (ok true)) |}];
  check_activation "tanh" Value.tanh;
  [%expect {| (tanh (ok true)) |}];
  check_activation "erf" Value.erf;
  [%expect {| (erf (ok true)) |}];
  check_activation "logsumexp" (Value.logsumexp ~dims:(`Just [ 1 ]) ~keep_dims:false);
  [%expect {| (logsumexp (ok true)) |}];
  check_activation
    "multi-axis logsumexp"
    (Value.logsumexp ~dims:(`Just [ -1; 0 ]) ~keep_dims:true);
  [%expect {| ("multi-axis logsumexp" (ok true)) |}];
  check_activation "log_softmax" (Value.log_softmax ~dim:(-1));
  [%expect {| (log_softmax (ok true)) |}]
;;

let%expect_test "padding and prefix sum gradients" =
  let squared_sum x = sum Value.O.(x * x) in
  let padding = [: ~before:1, ~after:2; ~before:0, ~after:1 :] in
  check ~name:"pad" ~f:(fun x -> squared_sum (Value.pad x ~padding)) m23;
  [%expect {| (pad (ok true)) |}];
  check ~name:"cumsum" ~f:(fun x -> squared_sum (Value.cumsum x ~dim:(-1))) m23;
  [%expect {| (cumsum (ok true)) |}]
;;

let%expect_test "convolution and pooling gradients" =
  let image =
    Tensor.reshape (Value.to_tensor_exn m23) ~dims:[: 1; 2; 3; 1 :] |> Value.of_tensor
  in
  let kernel =
    Tensor.of_list Float [ 1.; -3.; 4.; 2. ]
    |> Tensor.reshape ~dims:[: 2; 2; 1; 1 :]
    |> Value.of_tensor
  in
  let padding = ~height:(~before:1, ~after:0), ~width:(~before:0, ~after:1) in
  let conv x ~kernel = sum (Value.conv2d ~padding x ~kernel) in
  check ~name:"image" ~f:(fun x -> conv x ~kernel) image;
  [%expect {| (image (ok true)) |}];
  check ~name:"kernel" ~f:(fun kernel -> conv image ~kernel) kernel;
  [%expect {| (kernel (ok true)) |}];
  let window = ~height:2, ~width:2 in
  let stride = ~height:1, ~width:1 in
  check ~name:"max_pool" ~f:(fun x -> sum (Value.max_pool2d x ~window ~stride)) image;
  [%expect {| (max_pool (ok true)) |}];
  check ~name:"avg_pool" ~f:(fun x -> sum (Value.avg_pool2d x ~window ~stride)) image;
  [%expect {| (avg_pool (ok true)) |}]
;;

let%expect_test "finite-difference gradients through stable permutations" =
  check ~name:"sort" ~f:(fun x -> sum Value.O.(Value.sort x ~dim:0 * v3)) v3;
  [%expect {| (sort (ok true)) |}];
  check
    ~name:"top_k"
    ~f:(fun x ->
      let ~values, ~indices:_ = Value.top_k x ~dim:0 ~k:2 in
      sum values)
    v3;
  [%expect {| (top_k (ok true)) |}]
;;
