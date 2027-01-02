open! Core
open! Expect_test_helpers_core
open! Fox_core

let flag b = Value.of_tensor (Tensor.of_lit Bool b)
let vector xs = Value.of_tensor (Tensor.of_list Float xs)

(* Larger than the 1024 byte limit for embedding a capture as a literal. *)
let large x =
  Value.of_tensor (Tensor.of_typed (Tensor.Typed.create Float ~dims:[: 200 :] x))
;;

let first x = Value.slice x ~dim:0 ~start:0 ~stop:1
let show f = Or_error.try_with f |> [%sexp_of: Tensor.t Or_error.t] |> print_s
let cond = Fox_jit.cond (module Value) (module Value) ~result:`Host

let%expect_test "each branch reads its own captures" =
  let one, two = large 1., large 2. in
  let run =
    cond
      ~on_true:(fun x -> Value.add x (first one))
      ~on_false:(fun x -> Value.add x (first two))
      ()
    |> Staged.unstage
  in
  let call b =
    show (fun () -> run ~predicate:(flag b) (vector [ 10. ]) |> Value.to_tensor_exn)
  in
  call true;
  [%expect {| (Ok (11)) |}];
  call false;
  [%expect {| (Ok (12)) |}]
;;

let%expect_test "an index error in the false branch, and two input shapes" =
  let run =
    cond
      ~on_true:(fun _ -> vector [ 0. ])
      ~on_false:(fun indices ->
        Value.gather (vector [ 2.; 3. ]) ~dim:0 ~indices
        |> Value.slice ~dim:0 ~start:0 ~stop:1)
      ()
    |> Staged.unstage
  in
  let call b ids =
    show (fun () -> run ~predicate:(flag b) (Value.indices ids) |> Value.to_tensor_exn)
  in
  call true [: 5 :];
  [%expect {| (Ok (0)) |}];
  call false [: 5 :];
  [%expect {| (Error (Invalid_argument "Fox: index out of bounds")) |}];
  call false [: 1; 0 :];
  [%expect {| (Ok (3)) |}]
;;

let%expect_test "a step reads two large captures in order, for two carry shapes" =
  let one, two = large 1., large 2. in
  let transfers = Fox_jit.Transfers.create () in
  let run =
    Fox_jit.scan
      (module Value)
      ~transfers
      ~f:(fun ~carry ~input ->
        let like v = Value.broadcast v ~dims:(Value.dims carry) in
        let carry =
          Value.sub
            (Value.add carry (like (first one)))
            (like (Value.mul input (first two)))
        in
        ~carry, ~output:input)
      ()
    |> Staged.unstage
  in
  let xs = Value.of_tensor (Tensor.of_list2_exn Float [ [ 3. ]; [ 1. ] ]) in
  let call init =
    let ~carry, ~outputs:_ = run ~init:(vector init) xs in
    print_s [%sexp (Value.to_tensor_exn carry : Tensor.t)]
  in
  call [ 10. ];
  [%expect {| (4) |}];
  call [ 10.; 20. ];
  [%expect {| (4 14) |}];
  print_s [%sexp (transfers : Fox_jit.Transfers.t)];
  [%expect
    {|
    ((uploads             8)
     (downloads           2)
     (uploaded_elements   807)
     (downloaded_elements 3)
     (donations           0))
    |}]
;;

let%expect_test "a scan needs a leading axis" =
  let run =
    Fox_jit.scan (module Value) ~f:(fun ~carry ~input -> ~carry, ~output:input) ()
    |> Staged.unstage
  in
  show (fun () ->
    let ~carry:_, ~outputs = run ~init:(Value.of_float 0.) (Value.of_float 1.) in
    Value.to_tensor_exn outputs);
  [%expect {| (Error (Invalid_argument "Fox.scan: expected a leading axis")) |}]
;;

let%expect_test "scan checks the input layout even if the carry and sequence alias" =
  let pair = Fox.Spec.pair Fox.Spec.value Fox.Spec.value in
  let reversed = Fox.Spec.map pair ~f:Tuple2.swap ~f_inverse:Tuple2.swap in
  let step ~input ~output =
    let input =
      Fox.Spec.map
        input
        ~f:(fun (carry, input) -> ~carry, ~input)
        ~f_inverse:(fun (~carry, ~input) -> carry, input)
    in
    let output =
      Fox.Spec.map
        output
        ~f:(fun (carry, output) -> ~carry, ~output)
        ~f_inverse:(fun (~carry, ~output) -> carry, output)
    in
    Fox.Fn.create ~name:"double" ~input ~output (fun (~carry, ~input) ->
      ~carry:(Value.scale carry 2.), ~output:input)
  in
  let run = Fox.scan ~result:`Host (step ~input:reversed ~output:pair) in
  let xs = vector [ 2.; 3.; 4. ] in
  let call ~init =
    show (fun () ->
      let ~carry, ~outputs:_ = run ~init xs in
      Value.to_tensor_exn carry)
  in
  call ~init:(vector [ 1.; 1.; 1. ]);
  [%expect
    {|
    (Error (
      Invalid_argument
      "Fox.scan: the carry must precede the input in the step spec"))
    |}];
  call ~init:xs;
  [%expect
    {|
    (Error (
      Invalid_argument
      "Fox.scan: the carry must precede the input in the step spec"))
    |}];
  (* Output contracts check the returned labels independently of the loop's layout. *)
  let run = Fox.scan ~result:`Host (step ~input:pair ~output:reversed) in
  let ~carry, ~outputs = run ~init:xs xs in
  print_s [%sexp (Value.to_tensor_exn carry : Tensor.t)];
  print_s [%sexp (Value.to_tensor_exn outputs : Tensor.t)];
  [%expect {|
    (16 24 32)
    (2 3 4)
    |}]
;;

let%expect_test "branches share uploads but check the same indices against different \
                 bounds"
  =
  let table = large 3. in
  let indices = Value.indices [: 1 :] in
  let transfers = Fox_jit.Transfers.create () in
  let lookup table x = Value.add x (Value.gather table ~dim:0 ~indices) in
  let run =
    cond ~transfers ~on_true:(lookup table) ~on_false:(fun x -> lookup (first table) x) ()
    |> Staged.unstage
  in
  let x = Fox_jit.device_put (vector [ 2. ]) in
  let call b =
    let predicate = Fox_jit.device_put (flag b) in
    show (fun () -> run ~predicate x |> Value.to_tensor_exn);
    Fox_jit.release predicate
  in
  call true;
  [%expect {| (Ok (5)) |}];
  call false;
  [%expect {| (Error (Invalid_argument "Fox: index out of bounds")) |}];
  Fox_jit.release x;
  print_s [%sexp (Fox_jit.Transfers.uploads transfers : int)];
  [%expect {| 2 |}]
;;

let%expect_test "empty scans skip checked captures and handle a carry with no leaves" =
  let indices = Value.indices [: 2; 0 :] in
  let%fox step
    ~(carry : (Value.t option[@fox.spec Fox.Spec.option Fox.Spec.scalar]))
    ~(input : (Value.t[@shape [ 2 ]]))
    : carry:(Value.t option[@fox.spec Fox.Spec.option Fox.Spec.scalar])
      * output:(Value.t[@shape [ 2 ]])
    =
    ~carry, ~output:(Value.gather input ~dim:0 ~indices)
  in
  let run = Fox.scan ~result:`Host step in
  let call n =
    let ~carry, ~outputs =
      run ~init:None (Value.of_tensor (Tensor.zeros ~dims:[: n; 2 :]))
    in
    assert (Option.is_none carry);
    Value.dims outputs
  in
  let show_shape n =
    print_s [%sexp (Or_error.try_with (fun () -> call n) : int iarray Or_error.t)]
  in
  show_shape 0;
  [%expect {| (Ok (0 2)) |}];
  show_shape 1;
  [%expect {| (Error (Invalid_argument "Fox: index out of bounds")) |}]
;;

let%expect_test "a conditional branch can compute a gradient" =
  let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
  let run = Fox.cond ~result:`Host ~on_true:(Fox.grad square) ~on_false:square () in
  let call b =
    show (fun () -> run ~predicate:(flag b) (Value.of_float 3.) |> Value.to_tensor_exn)
  in
  call true;
  [%expect {| (Ok 6) |}];
  call false;
  [%expect {| (Ok 9) |}]
;;

let%expect_test "branch and step diagnostics include the two incompatible trees" =
  let run =
    cond ~on_true:Fn.id ~on_false:(fun _ -> Value.of_float 0.) () |> Staged.unstage
  in
  show (fun () -> run ~predicate:(flag true) (vector [ 1. ]) |> Value.to_tensor_exn);
  [%expect
    {|
    (Error (
      "Fox.cond: branch outputs differ"
      (on_true (Leaf ((dims (1)) (type_ Float))))
      (on_false (Leaf ((dims ()) (type_ Float))))))
    |}];
  let scan =
    Fox_jit.scan (module Value) ~f:(fun ~carry:_ ~input -> ~carry:input, ~output:input) ()
    |> Staged.unstage
  in
  show (fun () ->
    let ~carry, ~outputs:_ = scan ~init:(vector [ 2. ]) (vector [ 3. ]) in
    Value.to_tensor_exn carry);
  [%expect
    {|
    (Error (
      "Fox.scan: the step changed the carry"
      (before (Leaf ((dims (1)) (type_ Float))))
      (after (Leaf ((dims ()) (type_ Float))))))
    |}]
;;

let%expect_test "a branch can take an absent optional input with no tensor leaves" =
  let branch x _ = Value.of_float x in
  let run =
    Fox_jit.cond
      (module Treeable.Option (Value))
      (module Value)
      ~result:`Host
      ~on_true:(branch 3.)
      ~on_false:(branch 4.)
      ()
    |> Staged.unstage
  in
  let call b = show (fun () -> run ~predicate:(flag b) None |> Value.to_tensor_exn) in
  call true;
  [%expect {| (Ok 3) |}];
  call false;
  [%expect {| (Ok 4) |}]
;;

let%expect_test "a nested scan cannot mistake an outer weight for its own carry" =
  let xs = vector [ 1.; 2.; 3. ] in
  let%fox weighted_sum ~(weight : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
      =
      let carry = Value.add carry (Value.mul weight input) in
      ~carry, ~output:carry
    in
    let ~carry, ~outputs:_ = Fox.scan ~result:`Host step ~init:(Value.of_float 0.) xs in
    carry
  in
  let weight = Value.of_float 2. in
  print_s [%sexp ((weighted_sum [@fox]) ~weight : Value.t)];
  [%expect {| (Tensor 12 Float) |}];
  require_does_raise (fun () -> Fox.jit weighted_sum ~weight);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  let%fox outer ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    ~carry:input, ~output:((weighted_sum [@fox]) ~weight:carry)
  in
  require_does_raise (fun () -> Fox.scan outer ~init:weight xs);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}]
;;

let%expect_test "a nested conditional cannot mistake an outer value for a branch input" =
  let%fox outer (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox add (y : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.add x y in
    Fox.cond ~on_true:add ~on_false:add () ~predicate:(flag true) (Value.of_float 1.)
  in
  require_does_raise (fun () -> Fox.jit outer (Value.of_float 10.));
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}]
;;

let%expect_test "non-concrete inputs fail before tracing a branch or step" =
  let traces = ref 0 in
  let observe x =
    Int.incr traces;
    x
  in
  let run = cond ~on_true:observe ~on_false:observe () |> Staged.unstage in
  let scan =
    Fox_jit.scan
      (module Value)
      ~f:(fun ~carry ~input -> ~carry, ~output:(observe input))
      ()
    |> Staged.unstage
  in
  let reject input ~f =
    require_does_raise (fun () -> Staged.unstage (Fox_jit.jit' ~f ()) input)
  in
  let x = Value.of_float 1. in
  let xs = vector [ 1. ] in
  reject (flag true) ~f:(fun predicate -> run ~predicate x);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  reject x ~f:(run ~predicate:(flag true));
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  let last ~init xs =
    let ~carry, ~outputs:_ = scan ~init xs in
    carry
  in
  reject x ~f:(fun init -> last ~init xs);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  reject xs ~f:(last ~init:x);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    |}];
  print_s [%message "" ~traces:(!traces : int)];
  [%expect {| (traces 0) |}]
;;
