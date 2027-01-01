open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let flag x = Value.of_tensor (Tensor.of_lit Bool x)
let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let show x = print_s [%sexp (Value.to_tensor_exn x : Tensor.t)]

let%fox piecewise
  ~(x : (Value.t[@shape []]))
  ~(left : (Value.t[@shape []]))
  ~(right : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  let%fox yes (a : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let b = Value.O.((a * a) + left) in
    Value.mul b b
  in
  let%fox no (a : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul right a in
  Fox.Control.cond ~predicate:(Value.gt x (scalar 0.)) ~on_true:yes ~on_false:no x
;;

let%expect_test "only the selected branch contributes its residuals and gradients" =
  let left = scalar 3. in
  let right = scalar 5. in
  let both = Fox.grad_and_value piecewise in
  let show_result (~value, ~gradient:(~x, ~left, ~right)) =
    show value;
    show x;
    show left;
    show right
  in
  show_result (eval ~f:(fun () -> (both [@fox]) ~x:(scalar 2.) ~left ~right));
  [%expect {|
    49
    56
    14
    0
    |}];
  let run = Fox.jit ~result:`Host both in
  show_result (run ~x:(scalar 2.) ~left ~right);
  [%expect {|
    49
    56
    14
    0
    |}];
  show_result (run ~x:(scalar (-2.)) ~left ~right);
  [%expect {|
    -10
    5
    0
    -2
    |}];
  let push = Fox.jit ~result:`Host (Fox.jvp piecewise) in
  let tangents = ~x:(scalar 1.), ~left:(scalar 2.), ~right:(scalar 3.) in
  let ~value, ~tangent = push ~x:(scalar 2.) ~left ~right ~tangents in
  show value;
  show tangent;
  [%expect {|
    49
    84
    |}];
  let ~value, ~tangent = push ~x:(scalar (-2.)) ~left ~right ~tangents in
  show value;
  show tangent;
  [%expect {|
    -10
    -1
    |}]
;;

let%fox polynomial (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  let%fox cube (a : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.O.(a * a * a) in
  let%fox linear (a : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.add a a in
  Fox.Control.cond
    ~predicate:(Value.gt x (scalar 0.))
    ~on_true:(Fox.remat cube)
    ~on_false:linear
    x
;;

let%expect_test "a branch can replay, linearize, and differentiate twice" =
  let twice = Fox.jit ~result:`Host (Fox.grad (Fox.grad polynomial)) in
  show (twice (scalar 3.));
  [%expect {| 18 |}];
  show (twice (scalar (-1.)));
  [%expect {| 0 |}];
  eval ~f:(fun () ->
    let value, push = linearize' ~f:(polynomial [@fox]) ~primals:(scalar 3.) in
    show value;
    show (push (scalar 2.));
    show (push (scalar (-1.))));
  [%expect {|
    27
    54
    -27
    |}]
;;

let%expect_test "a branch can capture a traced value even with no explicit tensor input" =
  let%fox run (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox yes (_ : unit) : (Value.t[@shape []]) = Value.mul x x in
    let%fox no (_ : unit) : (Value.t[@shape []]) = scalar 1. in
    Fox.Control.cond ~on_true:yes ~on_false:no ~predicate:(Value.gt x (scalar 0.)) ()
  in
  let run = Fox.jit ~result:`Host (Fox.grad run) in
  show (run (scalar 3.));
  [%expect {| 6 |}];
  show (run (scalar (-3.)));
  [%expect {| 0 |}]
;;

let%expect_test "a branch inside a scan saves a boolean mask for its pullback" =
  let%fox sum (xs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let%fox yes (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
        Value.select ~mask:(Value.gt x (scalar 2.)) ~on_true:x ~on_false:(scalar 0.)
      in
      let%fox no (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.neg x in
      let y =
        Fox.Control.cond
          ~predicate:(Value.gt input (scalar 0.))
          ~on_true:yes
          ~on_false:no
          input
      in
      ~carry:(Value.add carry y), ~output:()
    in
    let ~carry, ~outputs:() = Fox.Control.scan step ~init:(scalar 0.) xs in
    carry
  in
  let run = Fox.jit ~result:`Host (Fox.grad_and_value sum) in
  let ~value, ~gradient = run (vector [ 1.; -2.; 3. ]) in
  show value;
  show gradient;
  [%expect {|
    5
    (0 -1 1)
    |}]
;;

let%expect_test "an inactive branch never checks a captured invalid index" =
  let%fox bad (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let y = Value.gather (vector [ 1.; 2. ]) ~dim:0 ~indices:(Value.of_i64 #2L) in
    Value.mul x y
  in
  let%fox pass (x : (Value.t[@shape []])) : (Value.t[@shape []]) = x in
  let%fox choose (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Fox.Control.cond ~on_true:bad ~on_false:pass ~predicate:(Value.gt x (scalar 0.)) x
  in
  let grad = Fox.grad choose in
  let eager x = eval ~f:(fun () -> (grad [@fox]) (scalar x)) in
  show (eager (-1.));
  [%expect {| 1 |}];
  require_does_raise (fun () -> eager 1.);
  [%expect {| (Invalid_argument "index 2 out of bounds for size 2") |}];
  let run = Fox.jit ~result:`Host grad in
  show (run (scalar (-1.)));
  [%expect {| 1 |}];
  require_does_raise (fun () -> run (scalar 1.));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  show (run (scalar (-2.)));
  [%expect {| 1 |}];
  show (Fox.jit ~result:`Host ~check_indices:false grad (scalar 1.));
  [%expect {| 2 |}]
;;

let%expect_test "the scalar predicate and both signatures are checked" =
  let%fox yes ~(x : (Value.t[@shape []])) ~(y : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.sub x y
  in
  let%fox no ~(x : (Value.t[@shape []])) ~(y : (Value.t[@shape []]))
    : (Value.t[@shape [ 1 ]])
    =
    Value.broadcast (Value.sub y x) ~dims:[: 1 :]
  in
  let choose ~predicate =
    eval ~f:(fun () ->
      Fox.Control.cond ~on_true:yes ~on_false:no ~predicate ~x:(scalar 1.) ~y:(scalar 2.))
  in
  require_does_raise (fun () -> choose ~predicate:(scalar 1.));
  [%expect {| (Invalid_argument "Fox.Control.cond: predicate must be a scalar Bool") |}];
  require_does_raise (fun () -> choose ~predicate:(flag true));
  [%expect
    {|
    ("Fox.Control.cond: branch outputs differ"
      (on_true (Leaf ((dims ()) (type_ Float))))
      (on_false (Leaf ((dims (1)) (type_ Float)))))
    |}]
;;

let%expect_test "a checkpoint replays a computed branch input from the scan item" =
  let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
  let%fox negate (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.neg x in
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    let term =
      Fox.Control.cond
        ~predicate:(Value.gt input (scalar 0.))
        ~on_true:square
        ~on_false:negate
        (Value.mul input input)
    in
    ~carry:(Value.add carry term), ~output:()
  in
  let run ~checkpoint =
    let step = if checkpoint then Fox.remat step else step in
    let%fox total (xs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
      let ~carry, ~outputs:() = Fox.Control.scan step ~init:(scalar 0.) xs in
      carry
    in
    let both = Fox.grad_and_value total in
    let ~value, ~gradient = Fox.jit ~result:`Host both (vector [ 2.; -3. ]) in
    show value;
    show gradient;
    let trace = Fox.Fn.trace both ~in_tree_def:(Value.tree_def ~dims:[: 2 :]) in
    let forward = List.hd_exn trace.regions in
    (* The only visible result is the final carry. *)
    let saved = Nonempty_list.length forward.results - 1 in
    print_s [%message (saved : int)]
  in
  run ~checkpoint:false;
  [%expect {|
    7
    (32 6)
    (saved 2)
    |}];
  run ~checkpoint:true;
  [%expect {|
    7
    (32 6)
    (saved 0)
    |}]
;;
