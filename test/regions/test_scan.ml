open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let show value = print_s [%sexp (Value.to_tensor_exn value : Tensor.t)]

let show_scan (~carry, ~outputs) =
  show carry;
  show outputs
;;

let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
  : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
  =
  ~carry:(Value.add carry input), ~output:(Value.mul carry input)
;;

let%fox apply ~(init : (Value.t[@shape []])) ~(inputs : (Value.t[@shape [ n ]]))
  : carry:(Value.t[@shape []]) * outputs:(Value.t[@shape [ n ]])
  =
  Fox.Control.scan step ~init inputs
;;

let%expect_test "both carry and output use the old carry" =
  let init = scalar 1. in
  let inputs = vector [ 2.; 3.; 5. ] in
  show_scan (eval ~f:(fun () -> (apply [@fox]) ~init ~inputs));
  [%expect {|
    11
    (2 9 30)
    |}];
  let run = Fox.jit ~result:`Host apply in
  show_scan (run ~init ~inputs);
  [%expect {|
    11
    (2 9 30)
    |}];
  show_scan (run ~init ~inputs:(vector []));
  [%expect {|
    1
    ((dims (0)))
    |}]
;;

let%expect_test "the joint tangent travels with the primal through the loop" =
  let init = scalar 1. in
  let inputs = vector [ 2.; 3.; 5. ] in
  let tangents = ~init:(scalar 3.), ~inputs:(vector [ 1.; 1.; 1. ]) in
  let show (~value, ~tangent) =
    show_scan value;
    show_scan tangent
  in
  show (eval ~f:(fun () -> (Fox.jvp apply [@fox]) ~init ~inputs ~tangents));
  [%expect {|
    11
    (2 9 30)
    6
    (7 15 31)
    |}];
  show (Fox.jit ~result:`Host (Fox.jvp apply) ~init ~inputs ~tangents);
  [%expect {|
    11
    (2 9 30)
    6
    (7 15 31)
    |}]
;;

let%expect_test "capture by identity when the inner and outer traces both start at v_0" =
  let calls = ref 0 in
  let%fox run (weight : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox block ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      Int.incr calls;
      ~carry:Value.O.((carry * weight) + input), ~output:()
    in
    let ~carry, ~outputs:() =
      Fox.Control.scan block ~init:(scalar 1.) (vector [ 1.; 2.; 3. ])
    in
    carry
  in
  let compiled = Fox.jit ~result:`Host run in
  show (compiled (scalar 2.));
  [%expect {| 19 |}];
  show (compiled (scalar 3.));
  print_s [%message (!calls : int)];
  [%expect {|
    45
    (!calls 1)
    |}];
  let ~value, ~tangent =
    Fox.jit ~result:`Host (Fox.jvp run) (scalar 2.) ~tangents:(scalar 1.)
  in
  show value;
  show tangent;
  [%expect {|
    19
    18
    |}]
;;

let%expect_test "integer and boolean leaves only occur in the primal" =
  let%fox weighted (weight : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox block
      ~(carry : total:(Value.t[@shape []]) * last:(Value.t[@shape []]))
      ~(input : id:(Value.t[@shape []]) * mask:(Value.t[@shape []]))
      : carry:(total:(Value.t[@shape []]) * last:(Value.t[@shape []]))
        * output:(mask:(Value.t[@shape []]) * id:(Value.t[@shape []]))
      =
      let ~total, ~last = carry in
      let ~id, ~mask = input in
      let v = Value.gather (vector [ 2.; 3.; 5. ]) ~dim:0 ~indices:id in
      let total =
        Value.select ~mask ~on_true:Value.O.(total + (weight * v)) ~on_false:total
      in
      ~carry:(~total, ~last:id), ~output:(~mask, ~id:last)
    in
    let ids = Value.indices [: 1; 0; 2 :] in
    let mask = Value.of_tensor (Tensor.of_list Bool [ true; false; true ]) in
    let ~carry:(~total, ~last), ~outputs:(~mask, ~id) =
      Fox.Control.scan
        block
        ~init:(~total:(scalar 0.), ~last:(Value.of_i64 #0L))
        (~id:ids, ~mask)
    in
    let _ = last, id, mask in
    total
  in
  let ~value, ~tangent =
    Fox.jit ~result:`Host (Fox.jvp weighted) (scalar 3.) ~tangents:(scalar 2.)
  in
  show value;
  show tangent;
  [%expect {|
    24
    16
    |}];
  show (Fox.jit ~result:`Host (Fox.grad weighted) (scalar 3.));
  [%expect {| 8 |}]
;;

let%fox gather_total (ids : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
  let table = vector [ 2.; 3.; 5. ] in
  let%fox block ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    ~carry:(Value.add carry (Value.gather table ~dim:0 ~indices:input)), ~output:()
  in
  let ~carry, ~outputs:() = Fox.Control.scan block ~init:(scalar 0.) ids in
  carry
;;

let%expect_test "an interior index failure survives later valid steps and cache hits" =
  let run = Fox.jit ~result:`Host gather_total in
  let bad = Value.indices [: 1; 4; 2 :] in
  show (run (Value.indices [: 1; 0; 2 :]));
  [%expect {| 10 |}];
  require_does_raise (fun () -> run bad);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  require_does_raise (fun () -> eval ~f:(fun () -> (gather_total [@fox]) bad));
  [%expect {| (Invalid_argument "index 4 out of bounds for size 3") |}];
  show (Fox.jit ~result:`Host ~check_indices:false gather_total bad);
  [%expect {| 13 |}];
  show (run (Value.indices [: 0; 0; 1 :]));
  [%expect {| 7 |}]
;;

let%expect_test "an empty scan never checks a captured invalid index" =
  let%fox skip (inputs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let%fox block ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let x = Value.gather (vector [ 1.; 2. ]) ~dim:0 ~indices:(Value.of_i64 #2L) in
      ~carry:Value.O.(carry + input + x), ~output:()
    in
    let ~carry, ~outputs:() = Fox.Control.scan block ~init:(scalar 7.) inputs in
    carry
  in
  show (eval ~f:(fun () -> (skip [@fox]) (vector [])));
  [%expect {| 7 |}];
  let run = Fox.jit ~result:`Host skip in
  show (run (vector []));
  [%expect {| 7 |}];
  require_does_raise (fun () -> run (vector [ 1. ]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "one structural body is retained at either depth" =
  let trace depth =
    let expr =
      Fox.Fn.trace
        apply
        ~in_tree_def:(Value.Tuple2.tree_def ~dims1:[::] ~dims2:[: depth :])
    in
    List.iter expr.regions ~f:(fun r ->
      let ~steps, ~body, ~reverse, ~carry, ~items =
        match r.body with
        | Scan { steps; body; reverse; carry; items } ->
          ~steps, ~body, ~reverse, ~carry, ~items
        | Cond _ -> failwith "expected a scan"
      in
      print_s
        [%message
          (steps : int)
            (reverse : bool)
            (carry : int)
            (items : int)
            ~equations:(List.length body.equations : int)
            ~results:(Nonempty_list.length r.results : int)])
  in
  trace 4;
  [%expect
    {|
    ((steps     4)
     (reverse   false)
     (carry     1)
     (items     1)
     (equations 2)
     (results   2))
    |}];
  trace 96;
  [%expect
    {|
    ((steps     96)
     (reverse   false)
     (carry     1)
     (items     1)
     (equations 2)
     (results   2))
    |}]
;;

let%expect_test "nested scans and primitive operations keep their evaluation order" =
  let%fox rows (xs : (Value.t[@shape [ n; m ]]))
    : carry:(Value.t[@shape []]) * outputs:(Value.t[@shape [ n ]])
    =
    let%fox row ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape [ m ]]))
      : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
      =
      let ~carry:total, ~outputs = Fox.Control.scan step ~init:carry input in
      ~carry:total, ~output:(Value.sum outputs ~dims:`All ~keep_dims:false)
    in
    Fox.Control.scan row ~init:(scalar 1.) xs
  in
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ [ 2.; 3. ]; [ 4.; 5. ] ]) in
  show_scan (Fox.jit ~result:`Host rows x);
  [%expect {|
    15
    (11 74)
    |}];
  let trace = Fox.Fn.trace rows ~in_tree_def:(Value.tree_def ~dims:[: 2; 2 :]) in
  let module Out = (val Fox.Spec.treeable (Fox.Fn.output rows)) in
  show_scan (eval ~f:(fun () -> eval_expr (module Value) (module Out) trace x));
  [%expect {|
    15
    (11 74)
    |}]
;;

let%expect_test "the traced body participates in the structural retrace key" =
  let add = ref true in
  let%fox run (xs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let%fox block ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let combine = if !add then Value.add else Value.mul in
      ~carry:(combine carry input), ~output:()
    in
    let ~carry, ~outputs:() = Fox.Control.scan block ~init:(scalar 0.) xs in
    carry
  in
  let run = Fox.jit ~retrace:true ~result:`Host run in
  show (run (vector [ 2.; 3. ]));
  [%expect {| 5 |}];
  add := false;
  show (run (vector [ 2.; 3. ]));
  [%expect {| 0 |}]
;;
