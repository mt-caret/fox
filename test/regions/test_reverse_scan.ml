open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let show value = print_s [%sexp (Value.to_tensor_exn value : Tensor.t)]

let%fox total
  ~(initial : (Value.t[@shape []]))
  ~(weights : (Value.t[@shape [ n ]]))
  ~(shared : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    ~carry:Value.O.(carry + (input * shared)), ~output:(Value.mul carry input)
  in
  let ~carry, ~outputs = Fox.Control.scan step ~init:initial weights in
  Value.add carry (Value.sum outputs ~dims:`All ~keep_dims:false)
;;

let%expect_test "final and stacked cotangents contribute in reverse order" =
  let initial = scalar 1. in
  let weights = vector [ 2.; 3.; 5. ] in
  let shared = scalar 2. in
  let both = Fox.grad_and_value total in
  let show_result (~value, ~gradient:(~initial, ~weights, ~shared)) =
    show value;
    show initial;
    show weights;
    show shared
  in
  show_result (eval ~f:(fun () -> (both [@fox]) ~initial ~weights ~shared));
  [%expect {|
    93
    11
    (19 17 13)
    41
    |}];
  let run = Fox.jit ~result:`Host both in
  show_result (run ~initial ~weights ~shared);
  [%expect {|
    93
    11
    (19 17 13)
    41
    |}];
  show_result (run ~initial ~weights:(vector []) ~shared);
  [%expect {|
    1
    1
    ((dims (0)))
    0
    |}]
;;

let%fox recurrent (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    ~carry:Value.O.((x * carry) + input), ~output:()
  in
  let ~carry, ~outputs:() = Fox.Control.scan step ~init:x (vector [ 2.; 3. ]) in
  carry
;;

let%expect_test "the initial carry also captured as a weight gives x^3 + 2x + 3" =
  let x = scalar 2. in
  let gradient = Fox.grad recurrent in
  let ~value, ~cotangent =
    Fox.jit ~result:`Host (Fox.vjp recurrent) x ~cotangents:(scalar 3.)
  in
  show value;
  show cotangent;
  [%expect {|
    15
    42
    |}];
  eval ~f:(fun () ->
    let value, push = linearize' ~f:(recurrent [@fox]) ~primals:x in
    show value;
    show (push (scalar 3.));
    show (push (scalar (-1.))));
  [%expect {|
    15
    42
    -14
    |}];
  show (Fox.jit ~result:`Host gradient x);
  [%expect {| 14 |}];
  show (Fox.jit ~result:`Host (Fox.grad gradient) x);
  [%expect {| 12 |}];
  let ~value, ~tangent =
    Fox.jit ~result:`Host (Fox.jvp gradient) x ~tangents:(scalar 3.)
  in
  show value;
  show tangent;
  [%expect {|
    14
    36
    |}]
;;

let%fox checkpointed ~(checkpoint : (bool[@static])) (x : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    let a = Value.mul input carry in
    let b = Value.mul a a in
    ~carry:(Value.mul b a), ~output:()
  in
  let block = if checkpoint then Fox.remat step else step in
  let ~carry, ~outputs:() = Fox.Control.scan block ~init:x (vector [ 2.; 1. ]) in
  carry
;;

let%expect_test "a checkpoint stores pre-step carries and reuses the input stack" =
  (* The input sequence is frozen. The reverse scan returns only the carry cotangent. *)
  let show_run ~checkpoint =
    let gradient = Fox.grad (checkpointed ~checkpoint) in
    show (Fox.jit ~result:`Host gradient (scalar 1.));
    let trace = Fox.Fn.trace gradient ~in_tree_def:(Value.tree_def ~dims:[::]) in
    List.iter trace.regions ~f:(fun r ->
      let ~steps, ~reverse, ~carry, ~items, ~body =
        match r.body with
        | Scan { steps; reverse; carry; items; body } ->
          ~steps, ~reverse, ~carry, ~items, ~body
        | Cond _ -> failwith "expected a scan"
      in
      print_s
        [%message
          (steps : int)
            (reverse : bool)
            (carry : int)
            (items : int)
            ~results:(Nonempty_list.length r.results : int)
            ~barriers:(Map.length (Expr.replay_inputs body) : int)])
  in
  show_run ~checkpoint:false;
  [%expect
    {|
    4608
    ((steps    2)
     (reverse  false)
     (carry    1)
     (items    1)
     (results  3)
     (barriers 0))
    ((steps    2)
     (reverse  true)
     (carry    1)
     (items    3)
     (results  1)
     (barriers 0))
    |}];
  show_run ~checkpoint:true;
  [%expect
    {|
    4608
    ((steps    2)
     (reverse  false)
     (carry    1)
     (items    1)
     (results  2)
     (barriers 0))
    ((steps    2)
     (reverse  true)
     (carry    1)
     (items    2)
     (results  1)
     (barriers 1))
    |}]
;;

let%expect_test "a differentiable parameter captured through two nested scans" =
  let%fox nested (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox row ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape [ m ]]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let%fox inner ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
        : carry:(Value.t[@shape []]) * output:unit
        =
        ~carry:Value.O.((carry * x) + input), ~output:()
      in
      let ~carry, ~outputs:() = Fox.Control.scan inner ~init:carry input in
      ~carry, ~output:()
    in
    let inputs = Value.of_tensor (Tensor.of_list2_exn Float [ [ 2.; 3. ]; [ 4.; 5. ] ]) in
    let ~carry, ~outputs:() = Fox.Control.scan row ~init:x inputs in
    carry
  in
  (* x^5 + 2x^3 + 3x^2 + 4x + 5 *)
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value nested) (scalar 2.) in
  show value;
  show gradient;
  [%expect {|
    73
    120
    |}]
;;

let%expect_test "a scan checkpoint recomputes the custom VJP residual" =
  let%fox identity (x : (Value.t[@shape []])) : (Value.t[@shape []]) = x in
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:x, ~residuals:(Value.mul x x)
  in
  let%fox backward
    ~(residuals : (Value.t[@shape []]))
    ~(cotangents : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.mul cotangents residuals
  in
  let call = Fox.custom_vjp identity ~residuals:Fox.Spec.scalar ~forward ~backward in
  let%fox f (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      ~carry:((call [@fox]) (Value.add carry input)), ~output:()
    in
    let ~carry, ~outputs:() =
      Fox.Control.scan (Fox.remat step) ~init:x (vector [ 1.; 2. ])
    in
    carry
  in
  let both = Fox.grad_and_value f in
  let ~value, ~gradient = Fox.jit ~result:`Host both (scalar 2.) in
  show value;
  show gradient;
  [%expect {|
    5
    225
    |}];
  let expr = Fox.Fn.trace both ~in_tree_def:(Value.tree_def ~dims:[::]) in
  let forward = List.hd_exn expr.regions in
  print_s [%message "forward" ~results:(Nonempty_list.length forward.results : int)];
  [%expect {| (forward (results 2)) |}]
;;

let%expect_test "an input with no floating leaves can still carry a shared gradient" =
  let%fox count (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox step ~(carry : unit) ~(input : (Value.t[@shape []]))
      : carry:unit * output:(Value.t[@shape []])
      =
      let () = carry in
      ~carry:(), ~output:(Value.select ~mask:input ~on_true:x ~on_false:(scalar 0.))
    in
    let flags = Value.of_tensor (Tensor.of_list Bool [ true; false; true ]) in
    let ~carry:(), ~outputs = Fox.Control.scan step ~init:() flags in
    Value.sum outputs ~dims:`All ~keep_dims:false
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value count) (scalar 7.) in
  show value;
  show gradient;
  [%expect {|
    14
    2
    |}]
;;

let%expect_test "custom JVP coefficients in a checkpointed step transpose" =
  let%fox identity (x : (Value.t[@shape []])) : (Value.t[@shape []]) = x in
  let%fox push
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.O.((primal + input) * tangent)
  in
  let call = Fox.custom_jvp identity ~tangent:push in
  let%fox f (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      ~carry:((call [@fox]) (Value.add carry input)), ~output:()
    in
    let ~carry, ~outputs:() =
      Fox.Control.scan (Fox.remat step) ~init:x (vector [ 1.; 2. ])
    in
    carry
  in
  let x = scalar 2. in
  let ~value, ~tangent = Fox.jit ~result:`Host (Fox.jvp f) x ~tangents:(scalar 1.) in
  show value;
  show tangent;
  [%expect {|
    5
    60
    |}];
  show (Fox.jit ~result:`Host (Fox.grad f) x);
  [%expect {| 60 |}]
;;

let%expect_test "a checkpoint inside a scanned pullback survives the next derivative" =
  let%fox identity (x : (Value.t[@shape []])) : (Value.t[@shape []]) = x in
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:x, ~residuals:x
  in
  let%fox cube (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.O.(x * x * x) in
  let run ~checkpoint ~scan =
    let cube = if checkpoint then Fox.remat cube else cube in
    let%fox backward
      ~(residuals : (Value.t[@shape []]))
      ~(cotangents : (Value.t[@shape []]))
      : (Value.t[@shape []])
      =
      Value.mul cotangents ((cube [@fox]) residuals)
    in
    let call = Fox.custom_vjp identity ~residuals:Fox.Spec.scalar ~forward ~backward in
    let%fox total (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
      let term input = (call [@fox]) (Value.add x input) in
      if scan
      then (
        let%fox step ~(carry : unit) ~(input : (Value.t[@shape []]))
          : carry:unit * output:(Value.t[@shape []])
          =
          ~carry, ~output:(term input)
        in
        let ~carry:(), ~outputs = Fox.Control.scan step ~init:() (vector [ 1.; 2. ]) in
        Value.sum outputs)
      else Value.add (term (scalar 1.)) (term (scalar 2.))
    in
    (* The custom first derivative is (x + 1)^3 + (x + 2)^3. *)
    let both = Fox.grad_and_value (Fox.grad total) in
    let ~value, ~gradient = Fox.jit ~result:`Host both (scalar 1.) in
    let expr = Fox.Fn.trace both ~in_tree_def:(Value.tree_def ~dims:[::]) in
    let blocks expr = Map.length (Expr.replay_inputs expr) in
    (* The second derivative traverses the pullback scan in forward order. Recomputing the
       square saves one output stack in the reverse scan. *)
    let replays, stacks =
      List.fold
        expr.regions
        ~init:(blocks expr, 0)
        ~f:(fun (replays, stacks) r ->
          match r.body with
          | Cond _ -> failwith "expected a scan"
          | Scan { steps = _; reverse; carry; items = _; body } ->
            if reverse
            then replays, stacks + Nonempty_list.length r.results - carry
            else replays + blocks body, stacks)
    in
    print_s
      [%message
        ""
          ~first:(Value.to_float_exn value : float)
          ~second:(Value.to_float_exn gradient : float)
          (replays : int)
          (stacks : int)]
  in
  run ~checkpoint:true ~scan:false;
  [%expect
    {|
    ((first   35)
     (second  39)
     (replays 2)
     (stacks  0))
    |}];
  run ~checkpoint:false ~scan:true;
  [%expect
    {|
    ((first   35)
     (second  39)
     (replays 0)
     (stacks  1))
    |}];
  run ~checkpoint:true ~scan:true;
  [%expect
    {|
    ((first   35)
     (second  39)
     (replays 1)
     (stacks  0))
    |}]
;;

let%expect_test "linearizing a checkpoint replays the expression feeding the scan" =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    ~carry:(Value.add carry (Value.mul input input)), ~output:()
  in
  let%fox sum_fourth_powers (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let ~carry, ~outputs:() = Fox.Control.scan step ~init:(scalar 0.) (Value.mul x x) in
    carry
  in
  let checkpoint = Fox.remat sum_fourth_powers in
  eval ~f:(fun () ->
    let value, push = linearize' ~f:(checkpoint [@fox]) ~primals:(vector [ 2.; 3. ]) in
    show value;
    show (push (vector [ 1.; 0. ]));
    show (push (vector [ 0.; 1. ])));
  [%expect {|
    97
    32
    108
    |}]
;;
