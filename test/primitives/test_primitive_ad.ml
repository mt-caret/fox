open! Core
open! Expect_test_helpers_core
open! Fox

let scalar x = Value.of_float x
let show x = print_s [%sexp (Value.to_float_exn x : float)]

let declare rules =
  let infer () = function
    | [: { Shape.type_ = T Float; dims = _ } as x; y :] when Shape.equal x y -> Ok x
    | _ -> Or_error.error_string "Expected two equally shaped Float operands"
  in
  let implementations =
    [: Primitive.Implements
         (Primitive.eager, fun () operands -> Tensor.mul operands.:(0) operands.:(1))
     ; Implements
         ( Fox_jit.Primitive.backend
         , fun () { operands; _ } -> Openxla.Op.mul operands.:(0) operands.:(1) )
    :]
  in
  Primitive.declare
    ~name:"product"
    (module Unit)
    ~infer
    (Iarray.append implementations rules)
;;

let%fox product
  ~(op : (unit Primitive.declaration[@static]))
  ~(left : (Value.t[@shape dims]))
  ~(right : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Primitive.call op ~static:() ~operands:[: left; right :]
;;

let push =
  Primitive.jvp (fun () ~operands ~primal:_ ~tangents ->
    let term i = Option.map tangents.:(i) ~f:(Value.mul operands.:(1 - i)) in
    match term 0, term 1 with
    | Some x, Some y -> Value.add x y
    | Some x, None | None, Some x -> x
    | None, None -> failwith "inactive primitive")
;;

let pull =
  Primitive.vjp (fun () ~operands ~active ~cotangent ->
    Iarray.mapi active ~f:(fun i requested ->
      if requested then Some (Value.mul cotangent operands.:(1 - i)) else None))
;;

let%fox square ~(op : (unit Primitive.declaration[@static])) (x : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  (product ~op [@fox]) ~left:x ~right:x
;;

let%expect_test "a pushforward can be transposed and differentiated again" =
  let op = declare [: push :] in
  let f = square ~op in
  let x = scalar 3. in
  let ~value, ~tangent = eval ~f:(fun () -> (jvp f [@fox]) x ~tangents:(scalar 2.)) in
  show value;
  show tangent;
  [%expect {|
    9
    12
    |}];
  show (jit ~result:`Host (grad f) x);
  [%expect {| 6 |}];
  show (jit ~result:`Host (grad (grad (remat f))) x);
  [%expect {| 2 |}]
;;

let%expect_test "an explicit pullback gets only active slots and adds repeated inputs" =
  let op = declare [: pull :] in
  let f = square ~op in
  let x = scalar 3. in
  show (eval ~f:(fun () -> (grad f [@fox]) x));
  [%expect {| 6 |}];
  show (jit ~result:`Host (grad (grad (remat f))) x);
  [%expect {| 2 |}];
  let%fox with_weight (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    (product ~op [@fox]) ~left:x ~right:(scalar 5.)
  in
  show (jit ~result:`Host (grad with_weight) x);
  [%expect {| 5 |}];
  require_does_raise (fun () -> eval ~f:(fun () -> (jvp f [@fox]) x ~tangents:x));
  [%expect
    {|
    ("Missing primitive implementation"
      (primitive (product ()))
      (backend "primitive JVP"))
    |}]
;;

let%expect_test "a pullback consumes an accumulated cotangent once, even with aliases" =
  let with_skip ~operand =
    declare
      [: Primitive.accumulating_vjp
           ~operand
           (fun () ~operands ~active ~cotangent ~accumulated ->
              print_s
                [%message
                  (active : bool iarray) ~received:(Option.is_some accumulated : bool)];
              Iarray.mapi active ~f:(fun i requested ->
                if not requested
                then None
                else (
                  let dx = Value.mul cotangent operands.:(1 - i) in
                  Some
                    (if i = operand
                     then Option.value_map accumulated ~default:dx ~f:(Value.add dx)
                     else dx))))
      :]
  in
  let op = with_skip ~operand:1 in
  let%fox aliased (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.add ((product ~op [@fox]) ~left:x ~right:x) x
  in
  let%fox left_frozen (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.add ((product ~op [@fox]) ~left:(scalar 5.) ~right:x) x
  in
  let%fox right_frozen (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.add ((product ~op [@fox]) ~left:x ~right:(scalar 5.)) x
  in
  let x = scalar 3. in
  show (eval ~f:(fun () -> (grad aliased [@fox]) x));
  [%expect {|
    ((active (true true)) (received true))
    7
    |}];
  show (jit ~result:`Host (grad left_frozen) x);
  [%expect {|
    ((active (false true)) (received true))
    6
    |}];
  show (jit ~result:`Host (grad right_frozen) x);
  [%expect {|
    ((active (true false)) (received false))
    6
    |}];
  let invalid = square ~op:(with_skip ~operand:2) in
  require_does_raise (fun () -> eval ~f:(fun () -> (grad invalid [@fox]) x));
  [%expect
    {| ("Invalid primitive accumulation operand" (primitive (product ())) (index 2)) |}]
;;

let%expect_test "a frozen primitive needs no derivative, even if its operands are traced" =
  let op = declare [::] in
  let%fox scale (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let k = Value.add (scalar 1.) (scalar 2.) in
    Value.mul x ((square ~op [@fox]) k)
  in
  show (jit ~result:`Host (grad scale) (scalar 7.));
  [%expect {| 9 |}];
  let ~value:_, ~tangent =
    jit ~result:`Host (jvp scale) (scalar 7.) ~tangents:(scalar 1.)
  in
  show tangent;
  [%expect {| 9 |}];
  (* An explicit zero seed still requires a pushforward. *)
  require_does_raise (fun () ->
    eval ~f:(fun () -> (jvp (square ~op) [@fox]) (scalar 7.) ~tangents:(scalar 0.)));
  [%expect
    {|
    ("Missing primitive implementation"
      (primitive (product ()))
      (backend "primitive JVP"))
    |}];
  require_does_raise (fun () -> jit ~result:`Host (grad (square ~op)) (scalar 7.));
  [%expect
    {|
    ("Missing primitive implementation"
      (primitive (product ()))
      (backend "primitive JVP"))
    |}]
;;

let%expect_test "a primitive frozen to the inner JVP can remain active outside it" =
  let op = declare [: pull :] in
  let%fox outer (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox inner (y : (Value.t[@shape []])) : (Value.t[@shape []]) =
      let coefficient = (square ~op [@fox]) (Value.add x (scalar 1.)) in
      Value.mul y coefficient
    in
    let ~value:_, ~tangent = (jvp inner [@fox]) (scalar 2.) ~tangents:(scalar 1.) in
    tangent
  in
  show (jit ~result:`Host (grad (remat outer)) (scalar 3.));
  [%expect {| 8 |}]
;;

let%expect_test "a stopped coefficient needs no primitive derivative at any order" =
  let op = declare [::] in
  let%fox scale (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.mul x ((square ~op [@fox]) (Value.stop_gradient x))
  in
  let%fox direction (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let ~value:_, ~tangent = (jvp scale [@fox]) x ~tangents:(scalar 1.) in
    tangent
  in
  let x = scalar 7. in
  show (eval ~f:(fun () -> (direction [@fox]) x));
  [%expect {| 49 |}];
  show (jit ~result:`Host (grad scale) x);
  [%expect {| 49 |}];
  show (jit ~result:`Host (grad (remat direction)) x);
  [%expect {| 0 |}]
;;

let%expect_test "a frozen scan input stays frozen as an explicit branch argument" =
  let op = declare [::] in
  let%fox scale ~(coefficient : (Value.t[@shape []])) ~(x : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.mul x ((square ~op [@fox]) coefficient)
  in
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:unit
    =
    let predicate = Value.gt input (scalar 0.) in
    let carry =
      Control.cond ~predicate ~on_true:scale ~on_false:scale ~coefficient:input ~x:carry
    in
    ~carry, ~output:()
  in
  let%fox run (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let coefficients = Value.of_tensor (Tensor.of_list Float [ 3.; -2. ]) in
    let ~carry, ~outputs:() = Control.scan (remat step) ~init:x coefficients in
    carry
  in
  let x = scalar 1. in
  let ~value:_, ~tangent = jit ~result:`Host (jvp run) x ~tangents:(scalar 2.) in
  show tangent;
  [%expect {| 72 |}];
  show (jit ~result:`Host (grad run) x);
  [%expect {| 36 |}]
;;

let traced_derivatives ~traces f =
  let forward = jit ~result:`Host (jvp f) in
  let reverse = jit ~result:`Host (grad f) in
  fun x ->
    let ~value:_, ~tangent = forward (scalar x) ~tangents:(scalar 2.) in
    let gradient = reverse (scalar x) in
    print_s
      [%message
        ""
          ~tangent:(Value.to_float_exn tangent : float)
          ~gradient:(Value.to_float_exn gradient : float)
          ~traces:(!traces : int)]
;;

let%expect_test "cond joins activity per result across both traces of a dynamic branch" =
  let op = declare [::] in
  let traces = ref 0 in
  let%fox branch ~(use_input : (bool[@static])) (x : (Value.t[@shape []]))
    : factor:(Value.t[@shape []]) * value:(Value.t[@shape []])
    =
    Int.incr traces;
    ~factor:(scalar 3.), ~value:(if use_input then x else scalar 1.)
  in
  let%fox f (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let ~factor, ~value =
      Control.cond
        ~predicate:(Value.gt x (scalar 0.))
        ~on_true:(branch ~use_input:false)
        ~on_false:(branch ~use_input:true)
        x
    in
    Value.mul ((square ~op [@fox]) factor) value
  in
  let run = traced_derivatives ~traces f in
  run 1.;
  [%expect {|
    ((tangent  0)
     (gradient 0)
     (traces   4))
    |}];
  run (-1.);
  [%expect {|
    ((tangent  18)
     (gradient 9)
     (traces   4))
    |}]
;;

let%expect_test "scan output activity comes from the step and an empty scan is identity" =
  let op = declare [::] in
  let traces = ref 0 in
  let%fox f ~(empty : (bool[@static])) (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
      =
      Int.incr traces;
      let carry = Value.add carry x in
      ~carry, ~output:(if empty then carry else input)
    in
    let items =
      Value.of_tensor (Tensor.of_list Float (if empty then [] else [ 2.; 3. ]))
    in
    let ~carry, ~outputs = Control.scan step ~init:(scalar 3.) items in
    let norm = Value.sum ((product ~op [@fox]) ~left:outputs ~right:outputs) in
    let scale = if empty then (square ~op [@fox]) carry else carry in
    Value.mul x (Value.add scale norm)
  in
  traced_derivatives ~traces (f ~empty:false) 2.;
  [%expect {|
    ((tangent  48)
     (gradient 24)
     (traces   2))
    |}];
  traced_derivatives ~traces (f ~empty:true) 2.;
  [%expect {|
    ((tangent  18)
     (gradient 9)
     (traces   4))
    |}]
;;

let%expect_test "an automatically transposed pushforward must be linear" =
  let op =
    declare
      [: Primitive.jvp (fun () ~operands:_ ~primal:_ ~tangents ->
           let x = Option.value_exn tangents.:(0) in
           Value.mul x x)
      :]
  in
  require_does_raise (fun () ->
    eval ~f:(fun () -> (grad (square ~op) [@fox]) (scalar 3.)));
  [%expect
    {|
    (Invalid_argument
     "Fox.custom_jvp: the tangent rule must be linear in its tangent argument")
    |}]
;;

let%expect_test "shape, type, arity and activity errors are reported at the rule" =
  let test rule =
    let op = declare [: rule :] in
    require_does_raise (fun () ->
      eval ~f:(fun () -> (grad (square ~op) [@fox]) (scalar 3.)))
  in
  test
    (Primitive.jvp (fun () ~operands:_ ~primal:_ ~tangents ->
       Value.reshape (Option.value_exn tangents.:(0)) ~dims:[: 1 :]));
  [%expect
    {|
    ("Primitive derivative has the wrong shape or type"
     (primitive (product ()))
     (expected ((dims ()) (type_ Float)))
     (actual ((dims (1)) (type_ Float))))
    |}];
  test (Primitive.vjp (fun () ~operands:_ ~active:_ ~cotangent -> [: Some cotangent :]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (\"Primitive pullback must return one gradient per active operand\"\n   (primitive (product ())) (active (true true)) (returned (true))))\n (expr  \"a_0[]: float ->\\\n       \\np_0 = call(a_0, a_0);\\\n       \\n( p_0 )\"))"
     ("Primitive pullback must return one gradient per active operand"
      (primitive (product ()))
      (active (true true))
      (returned (true))))
    |}];
  test
    (Primitive.vjp (fun () ~operands:_ ~active:_ ~cotangent -> [: None; Some cotangent :]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (\"Primitive pullback must return one gradient per active operand\"\n   (primitive (product ())) (active (true true)) (returned (false true))))\n (expr  \"a_0[]: float ->\\\n       \\np_0 = call(a_0, a_0);\\\n       \\n( p_0 )\"))"
     ("Primitive pullback must return one gradient per active operand"
      (primitive (product ()))
      (active   (true  true))
      (returned (false true))))
    |}];
  test
    (Primitive.vjp (fun () ~operands:_ ~active:_ ~cotangent ->
       [: Some cotangent; Some (Value.cast cotangent Float32) :]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "((exn\n  (\"Primitive derivative has the wrong shape or type\"\n   (primitive (product ())) (expected ((dims ()) (type_ Float)))\n   (actual ((dims ()) (type_ Float32)))))\n (expr  \"a_0[]: float ->\\\n       \\np_0 = call(a_0, a_0);\\\n       \\n( p_0 )\"))"
     ("Primitive derivative has the wrong shape or type"
      (primitive (product ()))
      (expected ((dims ()) (type_ Float)))
      (actual   ((dims ()) (type_ Float32)))))
    |}]
;;

module Directional_check = struct
  open! Base_quickcheck

  type t =
    { x : int list
    ; v : int list
    ; u : int list
    ; ids : int list
    }
  [@@deriving sexp_of]

  let width = 4

  let varies = function
    | [] -> false
    | first :: rest -> List.exists rest ~f:(fun x -> x <> first)
  ;;

  let generator =
    let open Generator.Let_syntax in
    let vector ~lo ~hi =
      Generator.list_with_length ~length:width (Generator.int_inclusive lo hi)
    in
    let small = vector ~lo:(-4) ~hi:4 in
    let direction = Generator.filter small ~f:varies in
    let%map x = small
    and v = direction
    and u = direction
    and ids = vector ~lo:0 ~hi:(width - 1) in
    { x; v; u; ids }
  ;;

  (* Keep a single specialization while shrinking. Halving preserves valid indices. *)
  let shrinker =
    let number =
      Shrinker.create (fun n ->
        if n = 0 then Sequence.empty else Sequence.singleton (n / 2))
    in
    let vector =
      Shrinker.filter (Shrinker.list number) ~f:(fun xs -> List.length xs = width)
    in
    let direction = Shrinker.filter vector ~f:varies in
    Shrinker.create (fun t ->
      Sequence.concat
        (Sequence.of_list
           [ Sequence.map (Shrinker.shrink vector t.x) ~f:(fun x -> { t with x })
           ; Sequence.map (Shrinker.shrink direction t.v) ~f:(fun v -> { t with v })
           ; Sequence.map (Shrinker.shrink direction t.u) ~f:(fun u -> { t with u })
           ; Sequence.map (Shrinker.shrink vector t.ids) ~f:(fun ids -> { t with ids })
           ]))
  ;;

  (* For f(x)[i] = x[i] * x[ids[i]], the centered difference of <u, f(x)> in direction v
     is exact with step one. Small integers keep all sums and products exactly
     representable and the reference independent of Fox's AD and gather. *)
  let reference { x; u; v; ids } =
    let objective sign =
      let z = List.map2_exn x v ~f:(fun a b -> a + (sign * b)) |> Iarray.of_list in
      List.foldi (List.zip_exn u ids) ~init:0 ~f:(fun i acc (weight, id) ->
        acc + (weight * z.:(i) * z.:(id)))
    in
    Float.of_int (objective 1 - objective (-1)) /. 2.
  ;;

  let%fox dot ~(left : (Value.t[@shape [ n ]])) ~(right : (Value.t[@shape [ n ]]))
    : (Value.t[@shape []])
    =
    Value.sum (Value.mul left right)
  ;;

  let%expect_test "primitive derivatives agree for nonuniform seeds and repeated indices" =
    let forward = declare [: push :] in
    let reverse = declare [: pull :] in
    let traces = ref 0 in
    let%fox check
      ~(x : (Value.t[@shape [ n ]]))
      ~(u : (Value.t[@shape [ n ]]))
      ~(v : (Value.t[@shape [ n ]]))
      ~(ids : (Value.t[@shape [ n ]]))
      : pushforward:(Value.t[@shape []])
        * transposed:(Value.t[@shape []])
        * pullback:(Value.t[@shape []])
      =
      Int.incr traces;
      let%fox f
        ~(op : (unit Primitive.declaration[@static]))
        (x : (Value.t[@shape [ n ]]))
        : (Value.t[@shape [ n ]])
        =
        (product ~op [@fox]) ~left:x ~right:(Value.gather x ~dim:0 ~indices:ids)
      in
      let ~value:_, ~tangent = (jvp (f ~op:forward) [@fox]) x ~tangents:v in
      let ~value:_, ~cotangent:via_push = (vjp (f ~op:forward) [@fox]) x ~cotangents:u in
      let ~value:_, ~cotangent:via_pull = (vjp (f ~op:reverse) [@fox]) x ~cotangents:u in
      ( ~pushforward:((dot [@fox]) ~left:u ~right:tangent)
      , ~transposed:((dot [@fox]) ~left:v ~right:via_push)
      , ~pullback:((dot [@fox]) ~left:v ~right:via_pull) )
    in
    let run = jit ~result:`Host check in
    let vector xs =
      Tensor.of_list Float (List.map xs ~f:Float.of_int) |> Value.of_tensor
    in
    let trials = 48 in
    Quickcheck.test
      generator
      ~seed:(`Deterministic "external-product")
      ~trials
      ~shrinker
      ~sexp_of:sexp_of_t
      ~f:(fun ({ x; u; v; ids } as sample) ->
        let ~pushforward, ~transposed, ~pullback =
          run
            ~x:(vector x)
            ~u:(vector u)
            ~v:(vector v)
            ~ids:(Value.indices (Iarray.of_list ids))
        in
        let expected = reference sample in
        if not
             (List.for_all [ pushforward; transposed; pullback ] ~f:(fun result ->
                Float.equal expected (Value.to_float_exn result)))
        then
          raise_s
            [%message
              "Inconsistent primitive derivatives"
                (expected : float)
                (pushforward : Value.t)
                (transposed : Value.t)
                (pullback : Value.t)]);
    print_s [%message (trials : int) ~traces:(!traces : int)];
    [%expect {|
      ((trials 48)
       (traces 1))
      |}]
  ;;
end
