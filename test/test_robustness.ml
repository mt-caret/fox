open! Core
open! Expect_test_helpers_core
open! Fox_core

(* Robustness regressions surfaced by the differential / multi-agent bug hunt. *)

let jit f x =
  Or_error.try_with (fun () ->
    Staged.unstage (Fox_jit.jit' ~f ()) x |> Value.to_tensor_exn)
;;

let vec l = Value.of_tensor (Tensor.of_list Float l)
let mat l = Value.of_tensor (Tensor.of_list2_exn Float l)

let%expect_test "cumsum rejects Boolean inputs even when no addition is needed" =
  let sum xs = Value.cumsum (Value.of_tensor (Tensor.of_list Bool xs)) ~dim:0 in
  require_does_raise (fun () -> sum []);
  [%expect {| (Invalid_argument "cumsum: expected a numeric tensor") |}];
  require_does_raise (fun () -> sum [ true ]);
  [%expect {| (Invalid_argument "cumsum: expected a numeric tensor") |}]
;;

let%expect_test "invalid spatial parameters are rejected before dispatch" =
  (* Without a handler, even the first padding broadcast or gather would raise an
     unhandled effect. *)
  let zeros dims = Value.of_tensor (Tensor.zeros ~dims) in
  let image = zeros [: 1; 3; 3; 1 :] in
  let kernel = zeros [: 2; 2; 1; 1 :] in
  let signal = zeros [: 1; 3; 1 :] in
  let widths = ~before:1, ~after:1 in
  let padding = ~height:widths, ~width:widths in
  let matrix = mat [ [ 1.; 2. ] ] in
  require_does_raise (fun () ->
    Value.pad matrix ~padding:[: widths; ~before:0, ~after:(-1) :]);
  [%expect {| (Invalid_argument "pad: negative width on axis 1 (before 0, after -1)") |}];
  require_does_raise (fun () ->
    Value.pad matrix ~padding:[: widths; ~before:Int.max_value, ~after:0 :]);
  [%expect {| (Invalid_argument "pad: dimension overflow on axis 1") |}];
  require_does_raise (fun () -> Value.conv2d signal ~kernel);
  [%expect {| (Invalid_argument "conv2d: expected rank 4 input, got shape (1 3 1)") |}];
  require_does_raise (fun () -> Value.conv2d image ~kernel:signal);
  [%expect {| (Invalid_argument "conv2d: expected rank 4 kernel, got shape (1 3 1)") |}];
  require_does_raise (fun () -> Value.conv2d image ~kernel:(zeros [: 2; 2; 3; 4 :]));
  [%expect
    {|
    (Invalid_argument
     "conv2d: input channels differ for input (1 3 3 1) and kernel (2 2 3 4)")
    |}];
  require_does_raise (fun () ->
    Value.conv2d image ~kernel ~padding ~stride:(~height:1, ~width:0));
  [%expect {| (Invalid_argument "conv2d: width stride must be positive, got 0") |}];
  require_does_raise (fun () ->
    Value.conv2d image ~kernel ~padding ~dilation:(~height:1, ~width:(-1)));
  [%expect {| (Invalid_argument "conv2d: width dilation must be positive, got -1") |}];
  require_does_raise (fun () -> Value.max_pool2d image ~window:(~height:2, ~width:0));
  [%expect {| (Invalid_argument "max_pool2d: width window must be positive, got 0") |}];
  require_does_raise (fun () -> Value.avg_pool1d signal ~stride:0 ~window:2);
  [%expect {| (Invalid_argument "avg_pool1d: length stride must be positive, got 0") |}];
  let kernel =
    Value.of_tensor (Tensor.zeros_of_shape { type_ = T Float32; dims = [: 2; 1; 1 :] })
  in
  require_does_raise (fun () -> Value.conv1d signal ~kernel ~padding:widths);
  [%expect
    {|
    (Invalid_argument
     "conv1d: expected matching precisions, got input Float and kernel Float32")
    |}]
;;

let%expect_test "convolution shares a single matrix product across batches and rows" =
  let kernel = Tensor.zeros ~dims:[: 2; 3; 2; 3 :] |> Value.of_tensor in
  let trace =
    build_expr' ~in_dims:[: 2; 6; 7; 2 :] ~f:(fun x -> Value.conv2d x ~kernel)
  in
  let products =
    List.filter_map trace.equations ~f:(fun eq ->
      match eq.op with
      | Matmul _ -> Some (Op.to_list eq.op |> List.map ~f:Expr.Atom.dims)
      | _ -> None)
  in
  print_s [%message (products : int iarray list list)];
  [%expect {|
    (products ((
      (50 12)
      (12 3))))
    |}]
;;

let%expect_test "eval unwinds failed operations at the call site" =
  let x = vec [ 1.; 2. ] in
  let gather i = Value.gather x ~dim:0 ~indices:(Value.indices [: i :]) in
  let result =
    eval ~f:(fun () ->
      try
        Exn.protect ~f:(fun () -> gather 2) ~finally:(fun () -> print_endline "cleanup")
      with
      | Invalid_argument message ->
        print_endline message;
        gather 1)
  in
  print_s [%sexp (Value.to_tensor_exn result : Tensor.t)];
  [%expect {|
    cleanup
    index 2 out of bounds for size 2
    (2)
    |}]
;;

let%expect_test "grad and linearize differentiate the fallback after an index error" =
  let x = vec [ 1.; 2. ] in
  let check op =
    let f x =
      Value.sum
        (try op x 2 with
         | Invalid_argument _ -> op x 1)
    in
    eval ~f:(fun () ->
      let gradient = grad' ~f ~x |> Value.to_tensor_exn in
      let _, pushforward = linearize' ~f ~primals:x in
      let tangent = pushforward (vec [ 3.; 5. ]) |> Value.to_float_exn in
      print_s [%message (gradient : Tensor.t) (tangent : float)])
  in
  check (fun x i -> Value.gather x ~dim:0 ~indices:(Value.indices [: i :]));
  [%expect {| ((gradient (0 1)) (tangent 5)) |}];
  check (fun x i ->
    Value.scatter_add x ~dim:0 ~indices:(Value.indices [: i; 0 :]) ~size:2);
  [%expect {| ((gradient (1 1)) (tangent 8)) |}]
;;

let%test_unit "grad skips an unused operation with a singular derivative" =
  let f x =
    let (_ : Value.t) = Value.log x in
    x
  in
  let gradient = eval ~f:(fun () -> grad' ~f ~x:(Value.of_float 0.)) in
  [%test_eq: float] (Value.to_float_exn gradient) 1.
;;

let%expect_test "grad still checks indices on a discarded forward result" =
  let x = vec [ 1.; 2. ] in
  let f x =
    let (_ : Value.t) = Value.gather x ~dim:0 ~indices:(Value.indices [: 2 :]) in
    Value.sum x
  in
  let gradient x = grad' ~f ~x in
  require_does_raise (fun () -> eval ~f:(fun () -> gradient x));
  [%expect {| (Invalid_argument "index 2 out of bounds for size 2") |}];
  let run = Staged.unstage (Fox_jit.jit' ~f:gradient ()) in
  require_does_raise (fun () -> run x);
  [%expect {| (Invalid_argument "index 2 out of bounds for size 2") |}]
;;

let%test_unit "allclose only accepts matching NaNs when requested" =
  let nan = Tensor.of_list Float [ Float.nan ] in
  let finite = Tensor.of_list Float [ 1. ] in
  let infinity = Tensor.of_list Float [ Float.infinity ] in
  assert (not (Tensor.allclose nan nan));
  assert (Tensor.allclose ~equal_nan:true nan nan);
  assert (not (Tensor.allclose ~equal_nan:true nan finite));
  assert (not (Tensor.allclose ~equal_nan:true finite nan));
  assert (not (Tensor.allclose ~equal_nan:true nan infinity));
  assert (not (Tensor.allclose finite infinity));
  assert (Tensor.allclose infinity infinity)
;;

let%expect_test "jit: reshape with -1 resolves (regression: previously aborted the \
                 process)"
  =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  let m = mat [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  print_s
    [%message
      "reshape [-1]"
        ~r:(jit (fun v -> Value.reshape v ~dims:[: -1 :]) m : Tensor.t Or_error.t)];
  [%expect {| ("reshape [-1]" (r (Ok (1 2 3 4 5 6)))) |}];
  print_s
    [%message
      "reshape [-1;2]"
        ~r:(jit (fun v -> Value.reshape v ~dims:[: -1; 2 :]) m : Tensor.t Or_error.t)];
  [%expect
    {|
    ("reshape [-1;2]" (
      r (
        Ok (
          (1 2)
          (3 4)
          (5 6)))))
    |}]
;;

let%expect_test "jit: a failed compilation does not poison later compilations" =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  (* The Fox call is well typed. Its faulty lowering adds a predicate to a float, leaving
     the XLA builder in an error state. The next compilation needs a fresh builder. *)
  let broken =
    Fox.Primitive.declare
      ~name:"broken"
      (module Unit)
      ~infer:(fun () -> function
        | [: { Shape.dims = [::]; type_ = T Float } as shape :] -> Ok shape
        | _ -> Or_error.error_string "Expected a Float scalar")
      [: Implements
           ( Fox_jit.Primitive.backend
           , fun () { builder; operands; _ } ->
               Openxla.Op.add operands.:(0) (Openxla.Op.scalar_pred builder true) )
      :]
  in
  let%fox call (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Fox.Primitive.call broken ~static:() ~operands:[: x :]
  in
  require_does_raise (fun () -> Fox.jit ~result:`Host call (Value.of_float 2.));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Binary op add with different element types: f64[] and pred[].\")") |}];
  print_s
    [%message
      "unrelated valid jit still works"
        ~r:(jit (fun x -> Value.O.(x * x)) (vec [ 1.; -2.; 3. ]) : Tensor.t Or_error.t)];
  [%expect {| ("unrelated valid jit still works" (r (Ok (1 4 9)))) |}]
;;

let%expect_test "jit: bool constants" =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  (* A returned bool constant, and one compared against a traced bool. *)
  let mask = Value.of_tensor (Tensor.of_list Bool [ true; false; true ]) in
  let zero3 = Value.of_tensor (Tensor.zeros ~dims:[: 3 :]) in
  let x = vec [ 1.; -2.; 3. ] in
  let check f =
    print_s
      [%message
        ""
          ~eager:(eval ~f:(fun () -> f x) |> Value.to_tensor_exn : Tensor.t)
          ~jit:(jit f x : Tensor.t Or_error.t)]
  in
  check (fun _ -> mask);
  [%expect {| ((eager (true false true)) (jit (Ok (true false true)))) |}];
  check (fun x -> Value.O.(Value.O.(x > zero3) = mask));
  [%expect {| ((eager (true true true)) (jit (Ok (true true true)))) |}]
;;

let%expect_test "jit: mixed outputs and a changing boolean constant" =
  let mask bits = Value.of_tensor (Tensor.of_list Bool bits) in
  let current = ref (mask [ true; false ]) in
  let run =
    Fox_jit.jit
      (module Value)
      (module Treeable.Tuple2 (Value) (Value))
      ~client:(Openxla.Client.cpu ())
      ~retrace:true
      ~f:(fun x -> Value.neg x, !current)
      ()
    |> Staged.unstage
  in
  let check () =
    let values, flags = run (vec [ 1.; -2. ]) in
    print_s
      [%sexp
        ((Value.to_tensor_exn values, Value.to_tensor_exn flags) : Tensor.t * Tensor.t)]
  in
  check ();
  [%expect {|
    ((-1   2)
     (true false))
    |}];
  current := mask [ false; true ];
  check ();
  [%expect {|
    ((-1    2)
     (false true))
    |}]
;;

let%expect_test "jit donation follows single-use elementwise paths in output order" =
  let module Pair = Treeable.Tuple2 (Value) (Value) in
  let x = mat [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  let in_tree_def = Pair.tree_of_t (x, x) |> Value_tree.to_def in
  let show f =
    let aliases =
      build_expr (module Pair) (module Pair) ~in_tree_def ~f
      |> Expr.inline_consts ~f:Option.some
      |> Fox_jit.donation_aliases
      |> List.map ~f:(fun { parameter; output } ->
        [%message "" (parameter : int) (output : int)])
    in
    print_s (Sexp.List aliases)
  in
  show (fun (x, y) -> Value.neg y, Value.O.(x * x));
  [%expect {|
    (((parameter 1) (output 0))
     ((parameter 0) (output 1)))
    |}];
  (* A literal on either side leaves the other operand eligible for donation. *)
  let bias = mat [ [ 2.; 3. ]; [ 4.; 5. ] ] in
  show (fun (x, y) -> Value.sub x bias, Value.sub bias y);
  [%expect {|
    (((parameter 0) (output 0))
     ((parameter 1) (output 1)))
    |}];
  (* [x] is shared. The second output can reuse [y]. *)
  show (fun (x, y) -> Value.neg x, Value.O.(x + y));
  [%expect {|
    ((
      (parameter 1)
      (output    1)))
    |}];
  (* Square matrices have matching dimensions even across a transpose or dot. *)
  show (fun (x, y) -> Value.transpose x, Value.matmul y y);
  [%expect {| () |}];
  show (fun (x, y) -> Value.O.(x > x), Value.reshape y ~dims:[: 4 :]);
  [%expect {| () |}]
;;

let%test_unit "jit donation preserves host arguments, constants and earlier results" =
  let bias = vec [ 3.; 5. ] in
  let x = vec [ 1.; -2. ] in
  let run =
    Fox_jit.jit
      (module Value)
      (module Treeable.Tuple2 (Value) (Value))
      ~f:(fun x -> Value.neg bias, Value.O.(x * x))
      ()
    |> Staged.unstage
  in
  let first = run x in
  let second = run (vec [ 2.; -3. ]) in
  let third = run x in
  let check value expected =
    assert (Tensor.allclose (Value.to_tensor_exn value) (Tensor.of_list Float expected))
  in
  check x [ 1.; -2. ];
  check bias [ 3.; 5. ];
  List.iter [ first; second; third ] ~f:(fun (neg_bias, _) -> check neg_bias [ -3.; -5. ]);
  check (snd first) [ 1.; 4. ];
  check (snd second) [ 4.; 9. ];
  check (snd third) [ 1.; 4. ]
;;

let%expect_test "grad of a constant preserves the vector input shape under jit (#3)" =
  let f x = grad' ~f:(fun _ -> Value.of_float 0.) ~x in
  let x = vec [ 1.; 1. ] in
  let eager = eval ~f:(fun () -> f x) in
  let compiled = Staged.unstage (Fox_jit.jit' ~f ()) x in
  print_s [%message (eager : Value.t) (compiled : Value.t)];
  [%expect
    {|
    ((eager (Tensor (0 0) (dims (2)) (type_ Float)))
     (compiled (Tensor (0 0) (dims (2)) (type_ Float))))
    |}]
;;

let%expect_test "gradients of outputs independent of the input are zero" =
  let x = Value.of_float 3. in
  print_s [%sexp (eval ~f:(fun () -> grad' ~f:(fun _ -> Value.of_float 5.) ~x) : Value.t)];
  [%expect {| (Tensor 0 Float) |}];
  (* A tuple output with a constant component: the constant's cotangent contributes
     nothing to the gradient, and its tangent is zero. *)
  let module Out = Treeable.Tuple2 (Value) (Value) in
  let f x = Value.O.(x * x), Value.of_float 5. in
  let vjp_result =
    eval ~f:(fun () ->
      let _, f_vjp = vjp (module Value) (module Out) ~f ~primals:x in
      f_vjp (Value.of_float 1., Value.of_float 1.))
  in
  let linearize_result =
    eval ~f:(fun () ->
      let _, f_lin = linearize (module Value) (module Out) ~f ~primals:x in
      f_lin (Value.of_float 1.))
  in
  print_s [%message (vjp_result : Value.t) (linearize_result : Value.t * Value.t)];
  [%expect
    {|
    ((vjp_result (Tensor 6 Float))
     (linearize_result (
       (Tensor 6 Float)
       (Tensor 0 Float))))
    |}]
;;
