open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let show x = print_s [%sexp (Value.to_float_exn x : float)]
let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x

let%fox save (x : (Value.t[@shape []]))
  : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
  =
  let y = Value.mul x x in
  ~value:y, ~residuals:y
;;

(* Deliberately different from the derivative of [square]. *)
let%fox pull ~(residuals : (Value.t[@shape []])) ~(cotangents : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  Value.mul cotangents residuals
;;

let custom = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward:save ~backward:pull

let%expect_test "a VJP-only rule replaces reverse linearization" =
  let ~value, ~cotangent =
    Fox.jit ~result:`Host (Fox.vjp custom) (scalar 3.) ~cotangents:(scalar 4.)
  in
  show value;
  show cotangent;
  [%expect {|
    9
    36
    |}];
  require_does_raise (fun () ->
    eval ~f:(fun () -> (Fox.jvp custom [@fox]) (scalar 3.) ~tangents:(scalar 4.)));
  [%expect {| (Invalid_argument "Fox.custom_vjp: forward mode requires a custom JVP") |}];
  require_does_raise (fun () ->
    eval ~f:(fun () -> linearize' ~f:(custom [@fox]) ~primals:(scalar 3.)));
  [%expect {| (Invalid_argument "Fox.custom_vjp: forward mode requires a custom JVP") |}]
;;

let%expect_test "residuals retain their dependence on the primal under remat" =
  let gradient = Fox.grad (Fox.remat custom) in
  show (Fox.jit ~result:`Host gradient (scalar 3.));
  [%expect {| 9 |}];
  show (Fox.jit ~result:`Host (Fox.grad gradient) (scalar 3.));
  [%expect {| 6 |}];
  let ~value, ~tangent =
    eval ~f:(fun () -> (Fox.jvp gradient [@fox]) (scalar 3.) ~tangents:(scalar 2.))
  in
  show value;
  show tangent;
  [%expect {|
    9
    12
    |}]
;;

(* At 3, [custom] specifies a pullback of 9, while differentiating its primal gives 6.
   Wrapping it in another derivative must preserve that distinction. *)
module Nested = struct
  module Case = struct
    type step =
      | Add_input
      | Duplicate
      | Negate
      | Checkpoint
      | Capture
    [@@deriving sexp_of, quickcheck]

    type t = step list [@@deriving sexp_of, quickcheck]
  end

  let%fox program ~(steps : (Case.t[@static])) (x : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    let f =
      List.fold steps ~init:(custom [@fox]) ~f:(fun f step ->
        match step with
        | Add_input -> fun x -> Value.add (f x) x
        | Duplicate ->
          fun x ->
            let y = f x in
            Value.add y y
        | Negate -> fun x -> Value.neg (f x)
        | Checkpoint ->
          let%fox block (x : (Value.t[@shape []])) : (Value.t[@shape []]) = f x in
          Fox.remat block [@fox]
        | Capture ->
          fun x ->
            (* Differentiating [f x * y] with respect to y recovers [f x]. *)
            let%fox inner (y : (Value.t[@shape []])) : (Value.t[@shape []]) =
              Value.mul (f x) y
            in
            (Fox.grad inner [@fox]) (scalar 1.))
    in
    f x
  ;;

  let property (steps : Case.t) =
    let expected =
      List.fold steps ~init:9. ~f:(fun d step ->
        match step with
        | Add_input -> d +. 1.
        | Duplicate -> d +. d
        | Negate -> -.d
        | Capture | Checkpoint -> d)
    in
    let actual =
      eval ~f:(fun () -> (Fox.grad (program ~steps) [@fox]) (scalar 3.))
      |> Value.to_float_exn
    in
    if not (Float.equal actual expected)
    then raise_s [%message "wrong pullback" (expected : float) (actual : float)]
  ;;

  let%test_unit "nested transforms preserve the owner of a custom pullback" =
    Quickcheck.test
      Case.quickcheck_generator
      ~seed:(`Deterministic "fox-trace-scope")
      ~sizes:(Sequence.cycle_list_exn [ 8; 6; 5; 4; 3; 2; 1; 0 ])
      ~trials:256
      ~shrinker:Case.quickcheck_shrinker
      ~sexp_of:Case.sexp_of_t
      ~f:property
  ;;
end

let%expect_test "one pullback receives duplicate, discarded and constant results" =
  let%fox pair ~(x : (Value.t[@shape []])) ~(y : (Value.t[@shape []]))
    : a:(Value.t[@shape []])
      * b:(Value.t[@shape []])
      * unused:(Value.t[@shape [ 4096 ]])
      * fixed:(Value.t[@shape []])
    =
    ~a:x, ~b:x, ~unused:(Value.broadcast y ~dims:[: 4096 :]), ~fixed:(scalar 7.)
  in
  let%fox forward ~(x : (Value.t[@shape []])) ~(y : (Value.t[@shape []]))
    : value:(a:(Value.t[@shape []])
            * b:(Value.t[@shape []])
            * unused:(Value.t[@shape [ 4096 ]])
            * fixed:(Value.t[@shape []]))
      * residuals:unit
    =
    ~value:((pair [@fox]) ~x ~y), ~residuals:()
  in
  let%fox backward
    ~(residuals : unit)
    ~(cotangents :
        a:(Value.t[@shape []])
        * b:(Value.t[@shape []])
        * unused:(Value.t[@shape [ 4096 ]])
        * fixed:(Value.t[@shape []]))
    : x:(Value.t[@shape []]) * y:(Value.t[@shape []])
    =
    let () = residuals in
    let ~a, ~b, ~unused, ~fixed = cotangents in
    let x = Value.add a (Value.scale b 2.) in
    let y = Value.add (Value.sum unused) (Value.scale fixed 3.) in
    ~x, ~y
  in
  let custom = Fox.custom_vjp pair ~residuals:Fox.Spec.unit ~forward ~backward in
  let%fox loss (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let ~a, ~b, ~unused:_, ~fixed = (custom [@fox]) ~x ~y:x in
    Value.O.(a + a + Value.scale b 3. + Value.scale fixed 5.)
  in
  (* A discarded array's zero cotangent should only need a scalar constant. *)
  let expr = Fox.Fn.trace (Fox.grad loss) ~in_tree_def:(Value.tree_def ~dims:[::]) in
  let arrays =
    Map.data expr.consts
    |> List.map ~f:Value.dims
    |> List.filter ~f:(Fn.non Iarray.is_empty)
  in
  print_s [%message (arrays : int iarray list)];
  [%expect {| (arrays ()) |}];
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value loss) (scalar 2.) in
  show value;
  show gradient;
  [%expect {|
    45
    23
    |}]
;;

let%expect_test "only live differentiated calls run backward, once per pull" =
  let count = ref 0 in
  let%fox backward
    ~(residuals : (Value.t[@shape []]))
    ~(cotangents : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Int.incr count;
    Value.mul residuals cotangents
  in
  let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward:save ~backward in
  let%fox sum (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    ignore ((f [@fox]) x : Value.t);
    let y = (f [@fox]) x in
    Value.add y y
  in
  let%fox scaled (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.mul ((f [@fox]) (scalar 3.)) x
  in
  let show_count () = print_s [%message (!count : int)] in
  eval ~f:(fun () ->
    show ((Fox.grad scaled [@fox]) (scalar 1.));
    show_count ();
    [%expect {|
      9
      (!count 0)
      |}];
    let ~value, ~tangent = (Fox.jvp scaled [@fox]) (scalar 2.) ~tangents:(scalar 3.) in
    show value;
    show tangent;
    [%expect {|
      18
      27
      |}];
    let _, pull = vjp' ~f:(sum [@fox]) ~primal:(scalar 2.) in
    show_count ();
    [%expect {| (!count 0) |}];
    show (pull (scalar 3.));
    show_count ();
    [%expect {|
      24
      (!count 1)
      |}];
    show (pull (scalar 5.));
    show_count ();
    [%expect {|
      40
      (!count 2)
      |}])
;;

let%expect_test "adjacent calls and checkpointed chains run in reverse order" =
  let%fox twice (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    (custom [@fox]) ((custom [@fox]) x)
  in
  show (Fox.jit ~result:`Host (Fox.grad (Fox.remat twice)) (scalar 2.));
  [%expect {| 64 |}]
;;

let%expect_test "a backward result with a different type or shape is diagnosed" =
  let check convert =
    let%fox backward
      ~(residuals : (Value.t[@shape []]))
      ~(cotangents : (Value.t[@shape []]))
      : Value.t
      =
      convert (Value.mul residuals cotangents)
    in
    let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward:save ~backward in
    require_does_raise (fun () -> eval ~f:(fun () -> (Fox.grad f [@fox]) (scalar 3.)))
  in
  check (fun x -> Value.cast x Float32);
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (Invalid_argument\n   \"Fox.custom_vjp: cotangents must match the input tree, shapes and types\"))\n (expr  \"a_0[]: float ->\\\n       \\np_0 = call(a_0);\\\n       \\n( p_0 )\"))"
     (Invalid_argument
      "Fox.custom_vjp: cotangents must match the input tree, shapes and types"))
    |}];
  check (fun x -> Value.broadcast x ~dims:[: 4 :]);
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (Invalid_argument\n   \"Fox.custom_vjp: cotangents must match the input tree, shapes and types\"))\n (expr  \"a_0[]: float ->\\\n       \\np_0 = call(a_0);\\\n       \\n( p_0 )\"))"
     (Invalid_argument
      "Fox.custom_vjp: cotangents must match the input tree, shapes and types"))
    |}]
;;

let%expect_test "retracing refreshes both sides of a custom pullback" =
  let rate = ref 2. in
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:(Value.mul x x), ~residuals:(Value.scale x !rate)
  in
  let%fox backward
    ~(residuals : (Value.t[@shape []]))
    ~(cotangents : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.scale (Value.mul cotangents residuals) !rate
  in
  let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward ~backward in
  let run = Fox.jit ~retrace:true ~result:`Host (Fox.grad f) in
  show (run (scalar 3.));
  [%expect {| 12 |}];
  rate := 4.;
  show (run (scalar 3.));
  [%expect {| 48 |}]
;;

let%expect_test "runtime indices and masks can reach backward through remat" =
  let%fox f
    ~(x : (Value.t[@shape []]))
    ~(mask : (Value.t[@shape []]))
    ~(ids : (Value.t[@shape [ 1 ]]))
    : (Value.t[@shape []])
    =
    let _ = mask, ids in
    Value.mul x x
  in
  let%fox forward
    ~(x : (Value.t[@shape []]))
    ~(mask : (Value.t[@shape []]))
    ~(ids : (Value.t[@shape [ 1 ]]))
    : value:(Value.t[@shape []])
      * residuals:(mask:(Value.t[@shape []]) * ids:(Value.t[@shape [ 1 ]]))
    =
    ~value:((f [@fox]) ~x ~mask ~ids), ~residuals:(~mask, ~ids)
  in
  let%fox backward
    ~(residuals : mask:(Value.t[@shape []]) * ids:(Value.t[@shape [ 1 ]]))
    ~(cotangents : (Value.t[@shape []]))
    : x:(Value.t[@shape []]) * mask:(Value.t[@shape []]) * ids:(Value.t[@shape [ 1 ]])
    =
    let ~mask, ~ids = residuals in
    let options = Value.of_tensor (Tensor.of_list Float [ 3.; 5. ]) in
    let rate = Value.gather options ~dim:0 ~indices:ids |> Value.reshape ~dims:[::] in
    let x =
      Value.select ~mask ~on_true:(Value.mul cotangents rate) ~on_false:(scalar 0.)
    in
    ~x, ~mask, ~ids
  in
  let residuals =
    Fox.Spec.map
      (Fox.Spec.pair Fox.Spec.scalar Fox.Spec.value)
      ~f:(fun (mask, ids) -> ~mask, ~ids)
      ~f_inverse:(fun (~mask, ~ids) -> mask, ids)
  in
  let custom = Fox.custom_vjp f ~residuals ~forward ~backward in
  let%fox derivative ~(x : (Value.t[@shape []])) ~(ids : (Value.t[@shape [ 1 ]]))
    : (Value.t[@shape []])
    =
    let%fox apply (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
      (custom [@fox]) ~x ~mask:(Value.gt x (scalar 0.)) ~ids
    in
    (Fox.grad (Fox.remat apply) [@fox]) x
  in
  let run = Fox.jit ~result:`Host derivative in
  show (run ~x:(scalar 1.) ~ids:(Value.indices [: 1 :]));
  [%expect {| 5 |}];
  show (run ~x:(scalar 1.) ~ids:(Value.indices [: 0 :]));
  [%expect {| 3 |}];
  show (run ~x:(scalar (-1.)) ~ids:(Value.indices [: 0 :]));
  [%expect {| 0 |}]
;;

let%expect_test "a hidden tracer cannot cross the forward or backward boundary" =
  let%fox missing (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox forward (y : (Value.t[@shape []]))
      : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
      =
      ~value:(Value.mul y y), ~residuals:x
    in
    (Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward ~backward:pull [@fox]) x
  in
  require_does_raise (fun () -> eval ~f:(fun () -> (Fox.grad missing [@fox]) (scalar 3.)));
  [%expect
    {|
    (Invalid_argument
     "Fox: pass traced values explicitly to a custom derivative rule")
    |}];
  let%fox missing (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox backward
      ~(residuals : (Value.t[@shape []]))
      ~(cotangents : (Value.t[@shape []]))
      : (Value.t[@shape []])
      =
      let _ = residuals in
      Value.mul x cotangents
    in
    (Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward:save ~backward [@fox]) x
  in
  require_does_raise (fun () -> eval ~f:(fun () -> (Fox.grad missing [@fox]) (scalar 3.)));
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (Invalid_argument\n   \"Fox: pass traced values explicitly to a custom derivative rule\"))\n (expr  \"a_0[]: float ->\\\n       \\np_0 = call(a_0);\\\n       \\n( p_0 )\"))"
     (Invalid_argument
      "Fox: pass traced values explicitly to a custom derivative rule"))
    |}]
;;

let%expect_test "a reversed forward spec can save either the input or the result" =
  let reversed =
    Fox.Spec.map
      (Fox.Spec.pair Fox.Spec.scalar Fox.Spec.scalar)
      ~f:(fun (residuals, value) -> ~value, ~residuals)
      ~f_inverse:(fun (~value, ~residuals) -> residuals, value)
  in
  let run ~save_output =
    let forward =
      Fox.Fn.create ~name:"forward" ~input:Fox.Spec.scalar ~output:reversed (fun x ->
        let value = Value.mul x x in
        ~value, ~residuals:(if save_output then value else x))
    in
    let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward ~backward:pull in
    show (eval ~f:(fun () -> (Fox.grad f [@fox]) (scalar 3.)))
  in
  run ~save_output:false;
  [%expect {| 3 |}];
  run ~save_output:true;
  [%expect {| 9 |}]
;;

let%expect_test "only the trace owning the argument can consume a custom VJP" =
  let%fox outer (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox inner (y : (Value.t[@shape []])) : (Value.t[@shape []]) =
      Value.mul ((custom [@fox]) x) y
    in
    (Fox.grad inner [@fox]) (scalar 1.)
  in
  show (eval ~f:(fun () -> (Fox.grad outer [@fox]) (scalar 3.)));
  [%expect {| 9 |}];
  show (Fox.jit ~result:`Host (Fox.grad outer) (scalar 3.));
  [%expect {| 9 |}];
  require_does_raise (fun () ->
    eval ~f:(fun () -> (Fox.jvp outer [@fox]) (scalar 3.) ~tangents:(scalar 1.)));
  [%expect {| (Invalid_argument "Fox.custom_vjp: forward mode requires a custom JVP") |}]
;;

let%expect_test "reject a non-differentiable forward result before recording the call" =
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:(Value.gt x (scalar 0.)), ~residuals:x
  in
  let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward ~backward:pull in
  require_does_raise (fun () -> eval ~f:(fun () -> (Fox.grad f [@fox]) (scalar 1.)));
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_vjp: only floating-point outputs have cotangents")
    |}]
;;

let%expect_test "authored specs can name the forward and backward components" =
  let named =
    Fox.Spec.tree
      (module struct
        type t = value:Value.t * residuals:Value.t

        let tree_of_t (~value, ~residuals) =
          Fox.Spec.node
            [ "answer", Value.tree_of_t value; "saved", Value.tree_of_t residuals ]
        ;;

        let t_of_tree tree =
          ( ~value:(Fox.Spec.field Fox.Spec.scalar tree "answer")
          , ~residuals:(Fox.Spec.field Fox.Spec.scalar tree "saved") )
        ;;
      end)
  in
  let forward =
    Fox.Fn.create ~name:"forward" ~input:Fox.Spec.scalar ~output:named (fun x ->
      ~value:(Value.mul x x), ~residuals:x)
  in
  let input =
    Fox.Spec.map
      named
      ~f:(fun (~value, ~residuals) -> ~residuals, ~cotangents:value)
      ~f_inverse:(fun (~residuals, ~cotangents) -> ~value:cotangents, ~residuals)
  in
  let backward =
    Fox.Fn.create
      ~name:"backward"
      ~input
      ~output:Fox.Spec.scalar
      (fun (~residuals, ~cotangents) -> Value.mul residuals cotangents)
  in
  let f = Fox.custom_vjp square ~residuals:Fox.Spec.scalar ~forward ~backward in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value f) (scalar 3.) in
  show value;
  show gradient;
  [%expect {|
    9
    3
    |}]
;;

let%expect_test "the primal output may have a different representation in a rule" =
  let output =
    Fox.Spec.tree
      (module struct
        type t = Value.t

        let tree_of_t x = Fox.Spec.node [ "result", Value.tree_of_t x ]
        let t_of_tree tree = Fox.Spec.field Fox.Spec.scalar tree "result"
      end)
  in
  let wrapped =
    Fox.Fn.create ~name:"square" ~input:Fox.Spec.scalar ~output (fun x -> Value.mul x x)
  in
  let f =
    Fox.custom_vjp wrapped ~residuals:Fox.Spec.scalar ~forward:save ~backward:pull
  in
  let ~value, ~cotangent =
    Fox.jit ~result:`Host (Fox.vjp f) (scalar 3.) ~cotangents:(scalar 2.)
  in
  show value;
  show cotangent;
  [%expect {|
    9
    18
    |}]
;;

let%expect_test "a checkpoint recomputes a custom residual in the pullback" =
  let show_trace f =
    let expr = Fox.Fn.trace (Fox.grad f) ~in_tree_def:(Value.tree_def ~dims:[::]) in
    let products =
      List.filter_map expr.equations ~f:(fun { var; op } ->
        match op with
        | Binary (Mul, _, _) -> Some (Map.find expr.replay_blocks var)
        | _ -> None)
    in
    print_s [%message (products : int option list)]
  in
  show_trace custom;
  [%expect {|
    (products (
      ()
      ()))
    |}];
  show_trace (Fox.remat custom);
  [%expect {|
    (products (
      ()
      (0)
      (0)))
    |}]
;;
