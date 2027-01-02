open! Core
open! Fox_core
open! Expect_test_helpers_core
module Sparse = Fox_loss.Sparse

let logits =
  Value.of_tensor
    (Tensor.of_list2_exn Float [ [ 1000.; 1000. ]; [ 0.; -1000. ]; [ 4.; 1. ] ])
;;

let%expect_test "without ignore_index every row counts, including repeated targets" =
  let targets = Value.indices [: 0; 0; 1 :] in
  let loss = Fox.jit ~result:`Host (Sparse.cross_entropy ()) in
  let accuracy = Fox.jit ~result:`Host (Sparse.accuracy ()) in
  let loss = loss ~targets logits |> Value.to_float_exn in
  let accuracy = accuracy ~targets logits |> Value.to_float_exn in
  let gradient =
    eval ~f:(fun () -> grad' ~x:logits ~f:((Sparse.cross_entropy () [@fox]) ~targets))
  in
  let round = Float.round_decimal ~decimal_digits:11 in
  let gradient =
    Tensor.Typed.map Float (Value.to_typed_tensor_exn Float gradient) ~f:round
  in
  print_s
    [%message
      ""
        ~loss:(round loss : float)
        ~accuracy:(round accuracy : float)
        (gradient : float Tensor.Typed.t)];
  [%expect
    {|
    ((loss     1.24724484404)
     (accuracy 0.66666666667)
     (gradient (
       (-0.16666666667 0.16666666667)
       (0              0)
       (0.31752470894  -0.31752470894))))
    |}]
;;

let%expect_test "packed training IDs need no bounds download through the pullback" =
  let%fox step
    ~(tokens : (Value.t[@shape [ batch; 4 ]]))
    (weights : (Value.t[@shape [ vocabulary; vocabulary ]]))
    : value:(Value.t[@shape []]) * gradient:(Value.t[@shape [ vocabulary; vocabulary ]])
    =
    let ids = Value.slice tokens ~dim:1 ~start:0 ~stop:3 in
    let targets = Value.slice tokens ~dim:1 ~start:1 ~stop:4 in
    let%fox loss (w : (Value.t[@shape [ n; n ]])) : (Value.t[@shape []]) =
      let logits = Value.gather w ~indices:ids ~dim:0 in
      (Sparse.cross_entropy () [@fox]) ~targets logits
    in
    (Fox.grad_and_value loss [@fox]) weights
  in
  let transfers = Fox_jit.Transfers.create () in
  let run = Fox.jit ~transfers step in
  let put tensor = Value.of_tensor tensor |> Fox_jit.device_put ~transfers in
  let host = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 1L; 1L; 0L ] ]) in
  let weights = put (Tensor.zeros ~dims:[: 2; 2 :]) in
  let check tokens =
    let ~value, ~gradient = run ~tokens weights in
    Fox_jit.release gradient;
    value
  in
  let first = check host in
  let tokens = Fox_jit.device_put ~transfers host in
  let second = check tokens in
  let downloads = Fox_jit.Transfers.downloads transfers in
  let loss value = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:11 in
  print_s
    [%message (downloads : int) ~host:(loss first : float) ~device:(loss second : float)];
  [%expect
    {|
    ((downloads 0)
     (host      0.69314718056)
     (device    0.69314718056))
    |}];
  List.iter [ tokens; weights; first; second ] ~f:Fox_jit.release
;;

let%expect_test "sparse cross-entropy and its gradient match dense masked targets" =
  let dense =
    Value.of_tensor (Tensor.of_list2_exn Float [ [ 0.; 1. ]; [ 1.; 0. ]; [ 0.; 0. ] ])
  in
  let targets = Value.indices [: 1; 0; -1 :] in
  let f (x, targets) =
    grad_and_value' ~f:((Sparse.cross_entropy ~ignore_index:(-1) () [@fox]) ~targets) ~x
  in
  let compiled =
    Fox_jit.jit (module Value.Tuple2) (module Value.With_gradient) ~f ~result:`Host ()
    |> Staged.unstage
  in
  let ~value:expected, ~gradient:grad =
    eval ~f:(fun () ->
      grad_and_value' ~x:logits ~f:((Fox_loss.cross_entropy [@fox]) ~targets:dense))
  in
  List.iter
    [ eval ~f:(fun () -> f (logits, targets)); compiled (logits, targets) ]
    ~f:(fun (~value:loss, ~gradient) ->
      require (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn loss));
      require (Tensor.allclose (Value.to_tensor_exn grad) (Value.to_tensor_exn gradient)));
  let ~value:zero, ~gradient = compiled (logits, Value.indices [: -1; -1; -1 :]) in
  print_s [%message "" ~all_ignored:(zero : Value.t) (gradient : Value.t)];
  [%expect
    {|
    ((all_ignored (Tensor 0 Float))
     (gradient (
       Tensor
       ((0 0)
        (0 0)
        (0 0))
       (dims (3 2))
       (type_ Float))))
    |}];
  require_does_raise (fun () -> compiled (logits, Value.indices [: 1; 2; 0 :]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "ignored rows contribute zero even when their logits are nonfinite" =
  let%fox step
    ~(targets : (Value.t[@shape [ rows ]]))
    (logits : (Value.t[@shape [ rows; classes ]]))
    : value:(Value.t[@shape []]) * gradient:(Value.t[@shape [ rows; classes ]])
    =
    let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
      (Sparse.cross_entropy ~ignore_index:99 () [@fox]) ~targets x
    in
    (Fox.grad_and_value loss [@fox]) logits
  in
  let run = Fox.jit ~result:`Host step in
  let batch =
    Tensor.of_list2_exn
      Float
      [ [ Float.nan; 0. ]
      ; [ 0.; Float.infinity ]
      ; [ Float.neg_infinity; Float.neg_infinity ]
      ; [ 0.; 0. ]
      ]
    |> Value.of_tensor
  in
  let mixed = Value.indices [: 99; 99; 99; 1 :] in
  let all = Value.indices [: 99; 99; 99; 99 :] in
  let show (~value, ~gradient) =
    print_s [%message (value : Value.t) (gradient : Value.t)]
  in
  show (eval ~f:(fun () -> (step [@fox]) ~targets:mixed batch));
  [%expect
    {|
    ((value (Tensor 0.69314718055994529 Float))
     (gradient (
       Tensor
       ((0   0)
        (0   0)
        (0   0)
        (0.5 -0.5))
       (dims (4 2))
       (type_ Float))))
    |}];
  let batch = eval ~f:(fun () -> Value.cast batch Float32) in
  show (run ~targets:mixed batch);
  [%expect
    {|
    ((value (Tensor 0.693147182 Float32))
     (gradient (
       Tensor
       ((0   0)
        (0   0)
        (0   0)
        (0.5 -0.5))
       (dims (4 2))
       (type_ Float32))))
    |}];
  show (run ~targets:all batch);
  [%expect
    {|
    ((value (Tensor 0 Float32))
     (gradient (
       Tensor
       ((0 0)
        (0 0)
        (0 0)
        (0 0))
       (dims (4 2))
       (type_ Float32))))
    |}];
  require_does_raise (fun () -> run ~targets:(Value.indices [: 99; 99; 99; 2 :]) batch);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "tied logits and an ignored row in the sparse loss Hessian" =
  let targets = Value.indices [: 0; -1 :] in
  let%fox loss (logits : (Value.t[@shape [ 2; 2 ]])) : (Value.t[@shape []]) =
    (Sparse.cross_entropy ~ignore_index:(-1) () [@fox]) ~targets logits
  in
  let matrix rows = Value.of_tensor (Tensor.of_list2_exn Float rows) in
  let logits = matrix [ [ 1e30; 1e30 ]; [ 1.; -1. ] ] in
  let tangents = matrix [ [ 1.; -1. ]; [ 3.; 1. ] ] in
  let push = Fox.jit ~result:`Host (Fox.jvp (Fox.grad_and_value loss)) in
  let ~value:(~value, ~gradient), ~tangent:(~value:slope, ~gradient:hessian_vector) =
    push logits ~tangents
  in
  print_s [%message (value : Value.t) (gradient : Value.t)];
  [%expect
    {|
    ((value (Tensor 0.69314718055994529 Float))
     (gradient (
       Tensor
       ((-0.5 0.5)
        (0    0))
       (dims (2 2))
       (type_ Float))))
    |}];
  print_s [%message (slope : Value.t) (hessian_vector : Value.t)];
  [%expect
    {|
    ((slope (Tensor -1 Float))
     (hessian_vector (
       Tensor
       ((0.5 -0.5)
        (0   0))
       (dims (2 2))
       (type_ Float))))
    |}]
;;

let%expect_test "accuracy stays on device and breaks ties by the lowest class ID" =
  let run = Fox.jit (Sparse.accuracy ~ignore_index:(-1) ()) in
  let result = run ~targets:(Value.indices [: 0; 1; -1 :]) logits in
  let on_device = Fox_jit.is_device result in
  print_s [%message (on_device : bool) (result : Value.t)];
  [%expect {| ((on_device true) (result (Tensor 0.5 Float))) |}];
  Fox_jit.release result
;;

let%expect_test "Bfloat16 accuracy keeps an odd mask count above 256 until division" =
  let targets =
    Value.indices
      (Iarray.init 258 ~f:(function
        | 0 -> -1
        | 1 -> 1
        | _ -> 0))
  in
  let logits =
    Tensor.Typed.create Bfloat16 ~dims:[: 258; 2 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  let accuracy = Sparse.accuracy ~ignore_index:(-1) () in
  let run = Fox.jit ~result:`Host accuracy in
  let eager = eval ~f:(fun () -> (accuracy [@fox]) ~targets logits) in
  let jit = run ~targets logits in
  print_s [%message (eager : Value.t) (jit : Value.t)];
  [%expect
    {|
    ((eager (Tensor 0.99609375 Bfloat16))
     (jit   (Tensor 0.99609375 Bfloat16)))
    |}]
;;

let%expect_test "online loss checks row and tile limits independently" =
  let trace dims =
    let in_tree_def = Value_tree.Def.leaf_of_shape { dims; type_ = T Bfloat16 } in
    Fox.Fn.trace Sparse.online_log_softmax ~in_tree_def
  in
  let expr = trace [: 64; 1024; 50_304 :] in
  print_s [%sexp (Expr.Atom.shape (Nonempty_list.hd expr.return_vals) : Shape.t)];
  [%expect {| ((dims (64 1024 50304)) (type_ Float32)) |}];
  require_does_raise (fun () -> trace [: 65_536; 32_768; 1 :]);
  [%expect
    {|
    (("Invalid primitive operands" (
       primitive (Fox_loss.Sparse.online_log_softmax ())))
     ("online_log_softmax: expected a nonempty Bfloat16 tensor with 32-bit row and column counts"
      (input ((dims (65536 32768 1)) (type_ Bfloat16)))))
    |}];
  require_does_raise (fun () -> trace [: 1; 0x7fff_f001 :]);
  [%expect
    {|
    (("Invalid primitive operands" (
       primitive (Fox_loss.Sparse.online_log_softmax ())))
     ("online_log_softmax: expected a nonempty Bfloat16 tensor with 32-bit row and column counts"
      (input ((dims (1 2147479553)) (type_ Bfloat16)))))
    |}]
;;

let%expect_test "online loss widens an empty batch and requires CUDA for rows" =
  let run = Fox.jit ~result:`Host (Sparse.online_cross_entropy ()) in
  let input rows =
    Tensor.Typed.create Bfloat16 ~dims:[: rows; 3 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  let empty = run ~targets:(Value.indices [::]) (input 0) in
  print_s [%message (empty : Value.t)];
  [%expect {| (empty (Tensor 0 Float32)) |}];
  require_does_raise (fun () -> run ~targets:(Value.indices [: 1 :]) (input 1));
  [%expect {| (Invalid_argument "Fox.online_log_softmax: requires a CUDA jit") |}]
;;
