open! Core
open! Fox_core

(* Robustness regressions surfaced by the differential / multi-agent bug hunt. *)

let jit f x =
  Or_error.try_with (fun () ->
    Staged.unstage (Fox_jit.jit' ~f ()) x |> Value.to_tensor_exn)
;;

let vec l = Value.of_tensor (Tensor.of_list Float l)
let mat l = Value.of_tensor (Tensor.of_list2_exn Float l)

let%expect_test "jit: reshape with -1 resolves (regression: previously aborted the \
                 process)"
  =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  let m = mat [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  print_s
    [%message
      "reshape [-1]"
        ~r:(jit (fun v -> Value.reshape v ~dims:[: -1 :]) m : Tensor.t Or_error.t)];
  print_s
    [%message
      "reshape [-1;2]"
        ~r:(jit (fun v -> Value.reshape v ~dims:[: -1; 2 :]) m : Tensor.t Or_error.t)];
  [%expect
    {|
    ("reshape [-1]" (r (Ok (1 2 3 4 5 6))))
    ("reshape [-1;2]" (r (Ok ((1 2) (3 4) (5 6)))))
    |}]
;;

let%expect_test "jit: a failed compilation does not poison later compilations" =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  (* Shape inference rejects every program that XLA's builder would, so hand-build an
     ill-typed [Expr]: adding an [f64] to a [pred] makes the builder record an error. A
     builder shared across compilations would replay that error from every later one. *)
  let x = { Expr.Var.name = "x"; shape = { dims = [::]; type_ = T Float } } in
  let b = { Expr.Var.name = "b"; shape = { dims = [::]; type_ = T Bool } } in
  let y = { Expr.Var.name = "y"; shape = { dims = [::]; type_ = T Float } } in
  let ill_typed =
    Expr.create
      ~parameters:[ x; b ]
      ~consts:Expr.Var.Map.empty
      ~equations:[ { var = y; op = Binary (Add, Var x, Var b) } ]
      ~return_vals:[ Var y ]
      ~out_tree_def:(Value.tree_def ~dims:[::])
  in
  (match Fox_jit.xla_callable ill_typed with
   | exception Openxla.Error message ->
     assert (String.is_substring message ~substring:"different element types")
   | _ -> failwith "OpenXLA accepted a float plus a predicate");
  print_s
    [%message
      "unrelated valid jit still works"
        ~r:(jit (fun x -> Value.O.(x * x)) (vec [ 1.; -2.; 3. ]) : Tensor.t Or_error.t)];
  [%expect {|
    ("unrelated valid jit still works" (r (Ok (1 4 9))))
    |}]
;;

let%expect_test "jit: bool constants" =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  (* A returned bool constant, and one compared against a traced bool. *)
  let mask = Value.of_tensor (Tensor.of_list Bool [ true; false; true ]) in
  let zero3 = Value.of_tensor (Tensor.zeros ~dims:[: 3 :]) in
  let x = vec [ 1.; -2.; 3. ] in
  List.iter
    [ (fun _ -> mask); (fun x -> Value.O.(Value.O.(x > zero3) = mask)) ]
    ~f:(fun f ->
      print_s
        [%message
          ""
            ~eager:(eval ~f:(fun () -> f x) |> Value.to_tensor_exn : Tensor.t)
            ~jit:(jit f x : Tensor.t Or_error.t)]);
  [%expect
    {|
    ((eager (true false true)) (jit (Ok (true false true))))
    ((eager (true true true)) (jit (Ok (true true true))))
    |}]
;;

let%expect_test "jit: mixed outputs and a changing boolean constant" =
  let mask bits = Value.of_tensor (Tensor.of_list Bool bits) in
  let current = ref (mask [ true; false ]) in
  let run =
    Fox_jit.jit
      (module Value)
      (module Treeable.Tuple2 (Value) (Value))
      ~client:(Openxla.Client.cpu ())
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
  current := mask [ false; true ];
  check ();
  [%expect {|
    ((-1 2) (true false))
    ((-1 2) (false true))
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
     (linearize_result ((Tensor 6 Float) (Tensor 0 Float))))
    |}]
;;
