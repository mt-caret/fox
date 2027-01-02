open! Core
open! Expect_test_helpers_core
open! Fox_core

let vector xs = Tensor.of_list Float xs |> Value.of_tensor
let matrix xs = Tensor.of_list2_exn Float xs |> Value.of_tensor
let show value = print_s [%sexp (value : Value.t)]

let%expect_test "unit has no leaves, including inside a labelled result" =
  let%fox start (() : unit) : state:(Value.t[@shape []]) * output:unit =
    ~state:(Value.of_float 7.), ~output:()
  in
  let ~state, ~output = Fox.jit start () in
  print_s [%message (state : Value.t) (output : unit)];
  [%expect {| ((state (Tensor 7 Float)) (output ())) |}];
  let%fox discard (_ : (Value.t[@shape []])) : unit = () in
  require_does_raise (fun () -> Fox.jit discard state);
  [%expect {| (Invalid_argument "Fox: a staged result needs at least one tensor") |}]
;;

let%expect_test "function transformations retain the dictionaries and shape contract" =
  let input = Fox.Spec.tensor [ Var "n" ] in
  let f =
    Fox.Fn.create ~name:"norm" ~input ~output:Fox.Spec.scalar (fun x ->
      Value.sum (Value.mul x x))
  in
  let x = vector [ 2.; 3. ] in
  let ~value:y, ~gradient:g = Fox.jit (Fox.grad_and_value f) x in
  print_s [%message (y : Value.t) (g : Value.t)];
  [%expect {| ((y (Tensor 13 Float)) (g (Tensor (4 6) (dims (2)) (type_ Float)))) |}];
  let ~value:_, ~tangent = Fox.jit (Fox.jvp f) x ~tangents:(vector [ 1.; 1. ]) in
  print_s [%message (tangent : Value.t)];
  [%expect {| (tangent (Tensor 10 Float)) |}];
  let ~value:_, ~cotangent = Fox.jit (Fox.vjp f) x ~cotangents:(Value.of_float 2.) in
  print_s [%message (cotangent : Value.t)];
  [%expect {| (cotangent (Tensor (8 12) (dims (2)) (type_ Float))) |}];
  require_does_raise (fun () -> Fox.jit (Fox.jvp f) x ~tangents:(vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function jvp norm" (
      "Fox shape mismatch"
      (path tangents)
      (axis 0)
      (dim (Var n))
      (expected 2)
      (actual   1)))
    |}];
  let trace = Fox.Fn.trace f ~in_tree_def:(Value.tree_def ~dims:[: 7 :]) in
  print_s [%sexp (Value_tree.Def.flatten trace.out_tree_def : Shape.t list)];
  [%expect {| (((dims ()) (type_ Float))) |}]
;;

let%expect_test "shape errors identify the tangent or cotangent argument" =
  let%fox cube (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.mul x (Value.mul x x)
  in
  let x = Value.of_float 2. in
  let seed = vector [ 1.; 2. ] in
  require_does_raise (fun () -> Fox.Fn.call (Fox.jvp cube) (x, seed));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function jvp cube" (
      "Fox rank mismatch"
      (path tangents.x)
      (prefix   ())
      (expected ())
      (actual (2))))
    |}];
  require_does_raise (fun () -> Fox.Fn.call (Fox.vjp cube) (x, seed));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function vjp cube" (
      "Fox rank mismatch"
      (path cotangents)
      (prefix   ())
      (expected ())
      (actual (2))))
    |}]
;;

let%expect_test "later arguments bind dimensions before arithmetic is evaluated" =
  let input =
    Fox.Spec.pair
      (Fox.Spec.tensor [ Mul (Var "h", Var "w") ])
      (Fox.Spec.tensor [ Var "h"; Var "w" ])
  in
  let f =
    Fox.Fn.create
      ~name:"flatten"
      ~input
      ~output:(Fox.Spec.tensor [ Mul (Var "w", Var "h") ])
      fst
  in
  let x = vector [ 1.; 2. ] in
  let call x = Fox.Fn.call f (x, matrix [ [ 1. ]; [ 2. ] ]) in
  show (call x);
  [%expect {| (Tensor (1 2) (dims (2)) (type_ Float)) |}];
  require_does_raise (fun () -> call (vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function flatten" (
      "Fox shape mismatch"
      (path input.fst)
      (axis 0)
      (dim (
        Mul
        (Var h)
        (Var w)))
      (expected 2)
      (actual   1)))
    |}]
;;

module Model : sig
  type t =
    { w : Value.t [@shape [ features ]]
    ; bias : Value.t [@shape []]
    }
  [@@deriving fox]
end = struct
  type t =
    { w : Value.t [@shape [ features ]]
    ; bias : Value.t [@shape []]
    }
  [@@deriving fox]
end

let%expect_test "derived record trees use current values in name order" =
  let show (model : Model.t) =
    let leaves = Model.tree_of_t model |> Value_tree.flatten in
    print_s [%sexp (leaves : Value.t list)]
  in
  show { w = vector [ 2.; 3. ]; bias = Value.of_float 1. };
  [%expect {| ((Tensor 1 Float) (Tensor (2 3) (dims (2)) (type_ Float))) |}];
  show { w = vector [ 4.; 5.; 6. ]; bias = Value.of_float 7. };
  [%expect {| ((Tensor 7 Float) (Tensor (4 5 6) (dims (3)) (type_ Float))) |}]
;;

let%fox predict ({ w; bias } : Model.t) (x : (Value.t[@shape [ batch; features ]]))
  : (Value.t[@shape [ batch ]])
  =
  let y = Value.matmul x w in
  Value.add y (Value.broadcast bias ~dims:(Value.dims y))
;;

let%expect_test "destructured records keep their input contracts and gradient structure" =
  let objective =
    fun%fox ~model:({ w; bias } : Model.t) (x : (Value.t[@shape [ features ]])) : Value.t ->
    Value.add (Value.sum (Value.mul w x)) bias
  in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = vector [ 4.; 5. ] in
  let with_model = Fox.jit (Fox.grad objective) ~model in
  let ~model:dm, dx = with_model x in
  print_s [%message (dm.w : Value.t) (dm.bias : Value.t) (dx : Value.t)];
  [%expect
    {|
    ((dm.w (Tensor (4 5) (dims (2)) (type_ Float)))
     (dm.bias (Tensor 1 Float))
     (dx (Tensor (2 3) (dims (2)) (type_ Float))))
    |}];
  let bad = { model with bias = x } in
  require_does_raise ~hide_positions:true (fun () -> Fox.jit objective ~model:bad x);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function test/test_fn.ml:LINE:COL"
     ("Fox rank mismatch"
       (path model.bias)
       (prefix   ())
       (expected ())
       (actual (2))))
    |}];
  require_does_raise (fun () -> Fox.jit predict bad (matrix [ [ 1.; 2. ] ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function predict" (
      "Fox rank mismatch"
      (path arg1.bias)
      (prefix   ())
      (expected ())
      (actual (2))))
    |}]
;;

let%expect_test "a whole-pattern alias names even the fields omitted by the pattern" =
  let%fox total ({ w; _ } as params : Model.t) : Value.t =
    Value.add (Value.sum w) params.bias
  in
  let bad : Model.t = { w = vector [ 2.; 3. ]; bias = vector [ 1. ] } in
  require_does_raise (fun () -> Fox.Fn.call total bad);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function total" (
      "Fox rank mismatch"
      (path params.bias)
      (prefix   ())
      (expected ())
      (actual (1))))
    |}]
;;

let%fox loss
  (model : Model.t)
  (x : (Value.t[@shape [ batch; features ]]))
  (y : (Value.t[@shape [ batch ]]))
  : (Value.t[@shape []])
  =
  let prediction : (Value.t[@shape [ batch ]]) = (predict [@fox]) model x in
  let diff = Value.sub prediction y in
  Value.sum (Value.mul diff diff)
;;

let%expect_test "record gradients, nested calls, and fresh bindings on every trace" =
  let%fox train_step (model : Model.t) (x : Value.t) (y : Value.t)
    : value:(Value.t[@shape []]) * gradient:Model.t
    =
    let%fox objective (params : Model.t) : Value.t = (loss [@fox]) params x y in
    (Fox.grad_and_value objective [@fox]) model
  in
  let run = Fox.jit train_step in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let ~value, ~gradient:grad = run model x y in
  print_s [%message (value : Value.t) (grad.w : Value.t) (grad.bias : Value.t)];
  [%expect
    {|
    ((value (Tensor 5 Float))
     (grad.w (Tensor (2 4) (dims (2)) (type_ Float)))
     (grad.bias (Tensor 6 Float)))
    |}];
  let ~value, ~gradient:grad =
    run model (matrix [ [ 1.; 1. ]; [ 1.; 0. ] ]) (vector [ 4.; 1. ])
  in
  print_s [%message (value : Value.t) (grad.w : Value.t)];
  [%expect
    {| ((value (Tensor 8 Float)) (grad.w (Tensor (8 4) (dims (2)) (type_ Float)))) |}];
  let ~value, ~gradient:grad = run model (matrix [ [ 1.; 1. ] ]) (vector [ 3. ]) in
  print_s [%message (value : Value.t) (grad.w : Value.t)];
  [%expect
    {| ((value (Tensor 9 Float)) (grad.w (Tensor (6 6) (dims (2)) (type_ Float)))) |}];
  require_does_raise (fun () -> run model x (vector [ 3. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function loss" (
      "Fox shape mismatch"
      (path y)
      (axis 0)
      (dim (Var batch))
      (expected 2)
      (actual   1)))
    |}];
  require_does_raise (fun () -> run { model with bias = y } x y);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function train_step"
     ("Fox rank mismatch"
       (path model.bias)
       (prefix   ())
       (expected ())
       (actual (2))))
    |}];
  require_does_raise (fun () -> run model (matrix [ [ 1. ]; [ 2. ] ]) y);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function loss" (
      "Fox shape mismatch"
      (path x)
      (axis 1)
      (dim (Var features))
      (expected 2)
      (actual   1)))
    |}];
  let ~value:v, ~gradient:grad = run model x y in
  print_s [%message (v : Value.t) (grad.bias : Value.t)];
  [%expect {|
    ((v         (Tensor 5 Float))
     (grad.bias (Tensor 6 Float)))
    |}]
;;

let%expect_test "the gradient has the full input structure and shape contract" =
  let grad = Fox.grad loss in
  let schema spec = Fox.Spec.Schema.sexp_of_t (Fox.Spec.schema spec) in
  let gradient = schema (Fox.Fn.output grad) in
  let inputs = schema (Fox.Fn.input loss) in
  print_s [%message (inputs : Sexp.t) (gradient : Sexp.t)];
  [%expect
    {|
    ((inputs (
       Node (
         (fst (
           Named model (
             Node ((w (Tensor (((Var features))))) (bias (Tensor (())))))))
         (snd (
           Node (
             (fst (
               Named x (
                 Tensor ((
                   (Var batch)
                   (Var features))))))
             (snd (Named y (Tensor (((Var batch))))))))))))
     (gradient (
       Node (
         (fst (
           Named model (
             Node ((w (Tensor (((Var features))))) (bias (Tensor (())))))))
         (snd (
           Node (
             (fst (
               Named x (
                 Tensor ((
                   (Var batch)
                   (Var features))))))
             (snd (Named y (Tensor (((Var batch)))))))))))))
    |}];
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let dm, dx, dy = Fox.jit (Fox.grad loss) model x y in
  print_s [%message (dm.w : Value.t) (dm.bias : Value.t) (dx : Value.t) (dy : Value.t)];
  [%expect
    {|
    ((dm.w (Tensor (2 4) (dims (2)) (type_ Float)))
     (dm.bias (Tensor 6 Float))
     (dx (
       Tensor
       ((4 6)
        (8 12))
       (dims (2 2))
       (type_ Float)))
     (dy (Tensor (-2 -4) (dims (2)) (type_ Float))))
    |}];
  let dm', dx', dy' = Fox.jit_uncurried grad (model, x, y) in
  print_s
    [%message (dm'.w : Value.t) (dm'.bias : Value.t) (dx' : Value.t) (dy' : Value.t)];
  [%expect
    {|
    ((dm'.w (Tensor (2 4) (dims (2)) (type_ Float)))
     (dm'.bias (Tensor 6 Float))
     (dx' (
       Tensor
       ((4 6)
        (8 12))
       (dims (2 2))
       (type_ Float)))
     (dy' (Tensor (-2 -4) (dims (2)) (type_ Float))))
    |}]
;;

let%fox flatten (x : (Value.t[@shape [ h; w ]])) : (Value.t[@shape [ h * w ]]) =
  Value.reshape x ~dims:[: -1 :]
;;

let%fox wrong (x : (Value.t[@shape [ b; n ]])) : (Value.t[@shape [ b; n ]]) =
  Value.transpose x
;;

let%fox chunk (size : (int[@static])) (x : (Value.t[@shape [ n ]]))
  : (Value.t[@shape [ n / size; size ]])
  =
  Value.reshape x ~dims:[: -1; size :]
[@@requires n mod size = 0]
;;

let%expect_test "static parameters, arithmetic, and checks before and after the body" =
  let a = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let flat = Fox.jit flatten a in
  print_s [%message (flat : Value.t)];
  [%expect {| (flat (Tensor (1 2 3 4 5 6) (dims (6)) (type_ Float))) |}];
  show (Fox.jit (chunk 3) flat);
  [%expect
    {|
    (Tensor
      ((1 2 3)
       (4 5 6))
      (dims (2 3))
      (type_ Float))
    |}];
  require_does_raise (fun () -> Fox.jit (chunk 4) flat);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function chunk" (
      "Fox requirement failed"
      (lhs (
        Mod
        (Var   n)
        (Const 4)))
      (relation Equal)
      (rhs (Const 0))
      (left  2)
      (right 0)))
    |}];
  require_does_raise (fun () -> Fox.jit (chunk 0) flat);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function chunk" (
      "Invalid dimension arithmetic" (
        t (
          Mod
          (Var   n)
          (Const 0)))))
    |}];
  require_does_raise (fun () -> Fox.jit wrong a);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function wrong" (
      "Fox shape mismatch"
      (path output)
      (axis 0)
      (dim (Var b))
      (expected 2)
      (actual   3)))
    |}]
;;

let%fox multiply (x : Value.t) (y : Value.t) : Value.t = Value.mul x y

let%expect_test "JIT defaults to curried positional arguments with a tupled alternative" =
  let run = Fox.jit multiply in
  let run_tuple = Fox.jit_uncurried multiply in
  let x, y = Value.of_float 2., Value.of_float 3. in
  let twice = run x in
  let curried = twice y in
  let tupled = run_tuple (x, y) in
  print_s [%message (curried : Value.t) (tupled : Value.t)];
  [%expect {|
    ((curried (Tensor 6 Float))
     (tupled  (Tensor 6 Float)))
    |}]
;;

let%expect_test "optional shapes and scalar results for gradients" =
  let x, y = Value.of_float 7., Value.of_float 3. in
  let%fox fixed_x (v : Value.t) : Value.t = Fox.Fn.call multiply (x, v) in
  show (eval ~f:(fun () -> Fox.Fn.call (Fox.grad fixed_x) y));
  [%expect {| (Tensor 7 Float) |}];
  let v = vector [ 1.; 2. ] in
  require_does_raise (fun () -> Fox.jit (Fox.grad multiply) v v);
  [%expect
    {| ("Fox gradient requires a float scalar" (shape ((dims (2)) (type_ Float)))) |}];
  let%fox positive (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.gt x (Value.of_float 0.)
  in
  require_does_raise (fun () -> Fox.jit (Fox.grad positive) x);
  [%expect
    {| ("Fox gradient requires a float scalar" (shape ((dims ()) (type_ Bool)))) |}]
;;

let%fox affine (x : Value.t) ((scale, bias) : Value.t * Value.t) : Value.t =
  Value.O.((x * scale) + bias)
;;

let%expect_test "a local objective can differentiate two inputs and capture a third" =
  let%fox gradients (x : Value.t) (params : Value.t * Value.t) : Value.t * Value.t =
    let scale, bias = params in
    let%fox objective (x : Value.t) (bias : Value.t) : Value.t =
      (affine [@fox]) x (scale, bias)
    in
    (Fox.grad objective [@fox]) x bias
  in
  let run = Fox.jit gradients in
  let show scale =
    let dx, dbias = run (Value.of_float 2.) (Value.of_float scale, Value.of_float 1.) in
    print_s [%message (dx : Value.t) (dbias : Value.t)]
  in
  show 3.;
  [%expect {|
    ((dx    (Tensor 3 Float))
     (dbias (Tensor 1 Float)))
    |}];
  show 5.;
  [%expect {|
    ((dx    (Tensor 5 Float))
     (dbias (Tensor 1 Float)))
    |}]
;;

let%expect_test "local Fox captures are fixed per trace unless retracing is requested" =
  let scale = ref (Value.of_float 3.) in
  let%fox scaled (x : Value.t) : Value.t = Value.mul x !scale in
  let f = Fox.grad_and_value scaled in
  let cached = Fox.jit f in
  let fresh = Fox.jit ~retrace:true f in
  let packed = Fox.jit_uncurried ~retrace:true f in
  let apply run x =
    let ~value, ~gradient = run (Value.of_float x) in
    print_s [%message (value : Value.t) (gradient : Value.t)]
  in
  List.iter [ cached; fresh; packed ] ~f:(fun run ->
    apply run 2.;
    [%expect
      {|
      ((value    (Tensor 6 Float))
       (gradient (Tensor 3 Float)))
      |}]);
  scale := Value.of_float 5.;
  apply cached 4.;
  [%expect {|
    ((value    (Tensor 12 Float))
     (gradient (Tensor 3  Float)))
    |}];
  apply fresh 4.;
  [%expect {|
    ((value    (Tensor 20 Float))
     (gradient (Tensor 5  Float)))
    |}];
  apply packed 4.;
  [%expect {|
    ((value    (Tensor 20 Float))
     (gradient (Tensor 5  Float)))
    |}]
;;

let%expect_test "absent and present optional arguments cache separate traces" =
  let traces = ref 0 in
  let%fox add ?(bias : Value.t option) (x : Value.t) : Value.t =
    Int.incr traces;
    match bias with
    | None -> x
    | Some bias -> Value.add x bias
  in
  let run = Fox.jit add in
  let x = Value.of_float 2. in
  show (run x);
  [%expect {| (Tensor 2 Float) |}];
  show (run ~bias:x x);
  [%expect {| (Tensor 4 Float) |}];
  show (run ~bias:(Value.of_float 5.) x);
  [%expect {| (Tensor 7 Float) |}];
  show (run x);
  [%expect {| (Tensor 2 Float) |}];
  print_s [%message "" ~traces:(!traces : int)];
  [%expect {| (traces 2) |}]
;;

let%expect_test "a nested Fox function can capture an outer differentiation input" =
  let%fox dot (weights : (Value.t[@shape [ n ]])) (x : (Value.t[@shape [ n ]]))
    : (Value.t[@shape []])
    =
    let%fox weighted (v : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
      Value.mul weights v
    in
    Value.sum ((weighted [@fox]) x)
  in
  let run = Fox.jit (Fox.grad dot) in
  let weights = vector [ 2.; 3. ] in
  let x = vector [ 4.; 5. ] in
  let dw, dx = run weights x in
  print_s [%message (dw : Value.t) (dx : Value.t)];
  [%expect
    {|
    ((dw (Tensor (4 5) (dims (2)) (type_ Float)))
     (dx (Tensor (2 3) (dims (2)) (type_ Float))))
    |}];
  require_does_raise (fun () -> run weights (vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function grad dot" (
      "Fox shape mismatch"
      (path x)
      (axis 0)
      (dim (Var n))
      (expected 2)
      (actual   1)))
    |}]
;;

let%expect_test "an outer gradient can differentiate a capture of the inner gradient" =
  let%fox slope (scale : Value.t) : Value.t =
    let%fox scaled (x : Value.t) : Value.t = Value.mul scale x in
    Fox.Fn.call (Fox.grad scaled) (Value.of_float 2.)
  in
  let ~value, ~gradient:derivative =
    Fox.jit (Fox.grad_and_value slope) (Value.of_float 3.)
  in
  print_s [%message (value : Value.t) (derivative : Value.t)];
  [%expect
    {|
    ((value      (Tensor 3 Float))
     (derivative (Tensor 1 Float)))
    |}]
;;

type alias = Value.t

let%fox custom (x : (alias[@fox.spec Fox.Spec.scalar])) : Value.t = x

let%fox split (x : (Value.t[@shape [ n ]]))
  : (Value.t[@shape [ n ]]) * (Value.t[@shape []])
  =
  x, Value.sum x
;;

let%expect_test "custom dictionaries, tuple results and inspectable signatures" =
  let v = vector [ 4.; 5. ] in
  require_does_raise (fun () -> Fox.Fn.call custom v);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function custom" (
      "Fox rank mismatch"
      (path x)
      (prefix   ())
      (expected ())
      (actual (2))))
    |}];
  let x, y = Fox.jit split v in
  print_s [%message (x : Value.t) (y : Value.t)];
  [%expect {| ((x (Tensor (4 5) (dims (2)) (type_ Float))) (y (Tensor 9 Float))) |}];
  let output = Fox.Fn.output split in
  let x', y' = Fox.Spec.t_of_tree output (Fox.Spec.tree_of_t output (x, y)) in
  print_s [%message (x' : Value.t) (y' : Value.t)];
  [%expect {| ((x' (Tensor (4 5) (dims (2)) (type_ Float))) (y' (Tensor 9 Float))) |}];
  print_s [%sexp (Fox.Fn.signature split : Fox.Fn.signature)];
  [%expect
    {|
    ((name split)
     (input (Named x (Tensor (((Var n))))))
     (output (Node ((fst (Tensor (((Var n))))) (snd (Tensor (()))))))
     (requires ()))
    |}]
;;

let%fox bounded_groups (width : (int[@static])) (x : (Value.t[@shape [ n ]]))
  : (Value.t[@shape [ n ]])
  =
  x
[@@requires width > 0 && n mod width = 0 && 1 <= n && n >= width && n <> 3 && n < 5]
;;

let%expect_test "check dimensions left to right, including before modulo" =
  let x = vector [ 0.; 1.; 2.; 3. ] in
  show (Fox.jit ~result:`Host (bounded_groups 2) x);
  [%expect {| (Tensor (0 1 2 3) (dims (4)) (type_ Float)) |}];
  require_does_raise (fun () -> Fox.jit (bounded_groups 0) x);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function bounded_groups"
     ("Fox requirement failed"
       (lhs (Const 0))
       (relation Greater)
       (rhs (Const 0))
       (left  0)
       (right 0)))
    |}];
  require_does_raise (fun () -> Fox.jit (bounded_groups (-1)) x);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function bounded_groups"
     ("Invalid dimension arithmetic" (t (Const -1))))
    |}];
  require_does_raise (fun () -> Fox.jit (bounded_groups 1) (vector [ 0.; 1.; 2. ]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function bounded_groups"
     ("Fox requirement failed"
       (lhs (Var n))
       (relation Not_equal)
       (rhs (Const 3))
       (left  3)
       (right 3)))
    |}];
  require_does_raise (fun () ->
    Fox.jit (bounded_groups 1) (vector [ 0.; 1.; 2.; 3.; 4. ]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function bounded_groups"
     ("Fox requirement failed"
       (lhs (Var n))
       (relation Less)
       (rhs (Const 5))
       (left  5)
       (right 5)))
    |}]
;;

let%expect_test "input contracts fail before the body runs" =
  let called = ref false in
  let f =
    Fox.Fn.create
      ~name:"bad"
      ~input:(Fox.Spec.tensor [ Var "n" ])
      ~output:Fox.Spec.value
      ~requires:
        [ { lhs = Mul (Const Int.max_value, Var "n"); relation = `Equal; rhs = Const 0 } ]
      (fun x ->
        called := true;
        x)
  in
  require_does_raise (fun () -> Fox.Fn.call f (vector [ 1.; 2. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function bad" (
      "Invalid dimension arithmetic" (
        t (
          Mul
          (Const 4611686018427387903)
          (Var   n)))))
    |}];
  print_s [%message "" ~called:(!called : bool)];
  [%expect {| (called false) |}];
  let unbound =
    Fox.Fn.create
      ~name:"unbound"
      ~input:Fox.Spec.value
      ~output:(Fox.Spec.tensor [ Var "unknown" ])
      Fn.id
  in
  require_does_raise (fun () -> Fox.Fn.call unbound (vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function unbound" (
      "Unbound dimension" (name unknown)))
    |}]
;;

let%expect_test "an intermediate check can fail before a valid scalar output" =
  let calls = ref 0 in
  let%fox reduce (x : (Value.t[@shape [ batch; width ]])) : (Value.t[@shape []]) =
    let hidden : (Value.t[@shape [ batch; width ]]) =
      Int.incr calls;
      Value.transpose x
    in
    Value.sum hidden
  in
  let trace dims = Fox.Fn.trace reduce ~in_tree_def:(Value.tree_def ~dims) in
  let _ = trace [: 2; 2 :] in
  require_does_raise (fun () -> trace [: 2; 3 :]);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function reduce" (
      "Fox shape mismatch"
      (path hidden)
      (axis 0)
      (dim (Var batch))
      (expected 2)
      (actual   3)))
    |}];
  print_s [%message "" ~calls:(!calls : int)];
  [%expect {| (calls 2) |}];
  let x = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  require_does_raise (fun () -> eval ~f:(fun () -> (reduce [@fox]) x));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function reduce" (
      "Fox shape mismatch"
      (path hidden)
      (axis 0)
      (dim (Var batch))
      (expected 2)
      (actual   3)))
    |}];
  require_does_raise (fun () -> Fox.jit reduce x);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function reduce" (
      "Fox shape mismatch"
      (path hidden)
      (axis 0)
      (dim (Var batch))
      (expected 2)
      (actual   3)))
    |}]
;;

let%expect_test "a nested binding gets fresh dimensions and the continuation keeps its \
                 own"
  =
  let%fox outer (x : (Value.t[@shape [ n; m ]])) : (Value.t[@shape []]) =
    let%fox inner (y : (Value.t[@shape [ n; m ]])) : Value.t =
      let (flat : (Value.t[@shape [ n * m ]])) = Value.reshape y ~dims:[: -1 :] in
      let restored : (Value.t[@shape [ m; n ]]) = Value.transpose y in
      Value.add restored (Value.reshape flat ~dims:(Value.dims restored))
    in
    let z : (Value.t[@shape [ n; m ]]) = (inner [@fox]) (Value.transpose x) in
    Value.sum z
  in
  let x = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  show (Fox.jit outer x);
  [%expect {| (Tensor 42 Float) |}]
;;

let%expect_test "intermediate dimensions use the static parameter despite shadowing" =
  let%fox blocks ~(width : (int[@static])) ~(x : (Value.t[@shape [ n ]])) : Value.t =
    let width = 2 in
    let h : (Value.t[@shape [ n / width; width ]]) =
      Value.reshape x ~dims:[: -1; width :]
    in
    h
  in
  let x = vector [ 1.; 2.; 3.; 4. ] in
  let y = eval ~f:(fun () -> (blocks ~width:2 [@fox]) ~x) in
  print_s [%message (y : Value.t)];
  [%expect
    {|
    (y (
      Tensor
      ((1 2)
       (3 4))
      (dims (2 2))
      (type_ Float)))
    |}];
  let run = Fox.jit (blocks ~width:4) in
  require_does_raise (fun () -> run ~x);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function blocks" (
      "Fox shape mismatch"
      (path h)
      (axis 0)
      (dim (
        Div
        (Var   n)
        (Const 4)))
      (expected 1)
      (actual   2)))
    |}]
;;

let%expect_test "static tuple patterns bind all dimensions used in the shape contract" =
  let%fox reshape
    ~dims:((rows, cols) : (int * int[@static]))
    (x : (Value.t[@shape [ rows * cols ]]))
    : (Value.t[@shape [ rows; cols ]])
    =
    Value.reshape x ~dims:[: rows; cols :]
  in
  let run = Fox.jit (reshape ~dims:(2, 3)) in
  show (run (vector [ 1.; 2.; 3.; 4.; 5.; 6. ]));
  [%expect
    {|
    (Tensor
      ((1 2 3)
       (4 5 6))
      (dims (2 3))
      (type_ Float))
    |}];
  require_does_raise (fun () -> run (vector [ 1.; 2. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function reshape" (
      "Fox shape mismatch"
      (path x)
      (axis 0)
      (dim (
        Mul
        (Const 2)
        (Const 3)))
      (expected 6)
      (actual   2)))
    |}]
;;

module Named = struct
  let%fox affine ~(scale : Value.t) (x : Value.t) ~bias:(b : Value.t) : Value.t =
    Value.O.((scale * x) + b)
  ;;
end

let%expect_test "labels survive currying, aliases, reordered calls, JIT and gradients" =
  let scale, x, bias = Value.of_float 2., Value.of_float 3., Value.of_float 4. in
  let args = ~scale, x, ~bias in
  let fn = Named.affine in
  let%fox use (x : Value.t) : Value.t =
    let partial = (fn [@fox]) ~bias in
    let fn x = partial x ~scale in
    fn x
  in
  show (Fox.jit use x);
  [%expect {| (Tensor 10 Float) |}];
  show (eval ~f:(fun () -> (Named.affine [@fox]) ~bias ~scale x));
  [%expect {| (Tensor 10 Float) |}];
  show (Fox.jit_uncurried fn args);
  [%expect {| (Tensor 10 Float) |}];
  let run = Fox.jit fn in
  let shifted = run ~bias in
  show (shifted x ~scale);
  [%expect {| (Tensor 10 Float) |}];
  let tupled : ((scale:Value.t * Value.t * bias:Value.t) -> Value.t) Fox.Fn.t =
    Fox.Fn.tupled fn
  in
  show (eval ~f:(fun () -> Fox.Fn.call tupled args));
  [%expect {| (Tensor 10 Float) |}];
  let ~scale:ds, dx, ~bias:db = Fox.jit (Fox.grad fn) ~scale x ~bias in
  print_s [%message (ds : Value.t) (dx : Value.t) (db : Value.t)];
  [%expect
    {|
    ((ds (Tensor 3 Float))
     (dx (Tensor 2 Float))
     (db (Tensor 1 Float)))
    |}]
;;

let%expect_test "val%fox preserves five mixed arguments through JIT and gradients" =
  let module M : sig
    val%fox difference
      :  ?bias:(Value.t[@shape []])
      -> a:(Value.t[@shape []])
      -> (Value.t[@shape []])
      -> b:(Value.t[@shape []])
      -> (Value.t[@shape []])
      -> (Value.t[@shape []])
  end = struct
    let%fox difference
      ?(bias : (Value.t[@shape []]) option)
      ~(a : (Value.t[@shape []]))
      (x : (Value.t[@shape []]))
      ~(b : (Value.t[@shape []]))
      (y : (Value.t[@shape []]))
      : (Value.t[@shape []])
      =
      let d = Value.O.((a * x) - (b * y)) in
      match bias with
      | None -> d
      | Some bias -> Value.add d bias
    ;;
  end
  in
  let a, x = Value.of_float 2., Value.of_float 3. in
  let b, y = Value.of_float 5., Value.of_float 7. in
  let bias = Value.of_float 11. in
  let run = Fox.jit (Fox.grad_and_value M.difference) in
  let partial = run ~b in
  let ~value, ~gradient:(~bias:dbias, ~a:da, dx, ~b:db, dy) = partial ~bias x ~a y in
  print_s [%message (value : Value.t)];
  show (Option.value_exn dbias);
  print_s [%message (da : Value.t) (dx : Value.t) (db : Value.t) (dy : Value.t)];
  [%expect
    {|
    (value (Tensor -18 Float))
    (Tensor 1 Float)
    ((da (Tensor 3  Float))
     (dx (Tensor 2  Float))
     (db (Tensor -7 Float))
     (dy (Tensor -5 Float)))
    |}];
  show (Fox.jit_uncurried M.difference (~bias:None, ~a, x, ~b, y));
  [%expect {| (Tensor -29 Float) |}]
;;

let%expect_test "four positional arguments and a flat tuple result preserve order" =
  let%fox rotate
    (a : (Value.t[@shape []]))
    (b : (Value.t[@shape []]))
    (c : (Value.t[@shape []]))
    (d : (Value.t[@shape []]))
    : (Value.t[@shape []])
      * (Value.t[@shape []])
      * (Value.t[@shape []])
      * (Value.t[@shape []])
    =
    b, c, d, a
  in
  let a, b = Value.of_float 1., Value.of_float 2. in
  let c, d = Value.of_float 3., Value.of_float 4. in
  let w, x, y, z = Fox.jit rotate a b c d in
  print_s [%message (w : Value.t) (x : Value.t) (y : Value.t) (z : Value.t)];
  [%expect
    {|
    ((w (Tensor 2 Float))
     (x (Tensor 3 Float))
     (y (Tensor 4 Float))
     (z (Tensor 1 Float)))
    |}]
;;

let%expect_test "labelled tuples round trip as a single argument and as a result" =
  let%fox swap ((~left, ~right) : left:Value.t * right:Value.t)
    : right:Value.t * left:Value.t
    =
    ~right, ~left
  in
  let left, right = Value.of_float 1., Value.of_float 2. in
  let ~right:r, ~left:l = Fox.jit swap (~left, ~right) in
  print_s [%message (l : Value.t) (r : Value.t)];
  [%expect {|
    ((l (Tensor 1 Float))
     (r (Tensor 2 Float)))
    |}]
;;

let%expect_test "an intermediate validates existing bindings without adding new \
                 dimensions"
  =
  let%fox check (x : Value.t) : Value.t =
    let named : (Value.t[@shape [ unbound ]]) = x in
    named
  in
  let x = vector [ 1.; 2. ] in
  require_does_raise (fun () -> Fox.Fn.call check x);
  [%expect
    {| (src/exn.ml.Reraised "Fox function check" ("Unbound dimension" (name unbound))) |}];
  let%fox rank (x : Value.t) : Value.t =
    let scalar : (Value.t[@shape []]) = x in
    scalar
  in
  require_does_raise (fun () -> Fox.Fn.call rank x);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function rank" (
      "Fox rank mismatch"
      (path scalar)
      (prefix   ())
      (expected ())
      (actual (2))))
    |}]
;;

let%expect_test "positional partial application delays the contract check until the call" =
  let%fox dot (x : (Value.t[@shape [ n ]])) (y : (Value.t[@shape [ n ]])) : Value.t =
    Value.sum (Value.mul x y)
  in
  let with_x = (dot [@fox]) (vector [ 2.; 3. ]) in
  show (eval ~f:(fun () -> with_x (vector [ 1.; 2. ])));
  [%expect {| (Tensor 8 Float) |}];
  require_does_raise (fun () -> with_x (vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function dot" (
      "Fox shape mismatch"
      (path y)
      (axis 0)
      (dim (Var n))
      (expected 2)
      (actual   1)))
    |}]
;;

let%expect_test "labelled AD calls preserve partial application and packed seeds" =
  let scale, x, bias = Value.of_float 2., Value.of_float 3., Value.of_float 4. in
  let seed = Value.of_float 2. in
  let tangents = ~scale:seed, seed, ~bias:seed in
  let run = Fox.jit (Fox.grad_and_value Named.affine) in
  let partial = run ~bias in
  let ~value:y, ~gradient:(~scale:ds, dx, ~bias:db) = partial x ~scale in
  print_s [%message (y : Value.t) (ds : Value.t) (dx : Value.t) (db : Value.t)];
  [%expect
    {|
    ((y  (Tensor 10 Float))
     (ds (Tensor 3  Float))
     (dx (Tensor 2  Float))
     (db (Tensor 1  Float)))
    |}];
  let ~scale:ds', dx', ~bias:db' =
    eval ~f:(fun () -> (Fox.grad Named.affine [@fox]) ~bias x ~scale)
  in
  print_s [%message (ds' : Value.t) (dx' : Value.t) (db' : Value.t)];
  [%expect
    {|
    ((ds' (Tensor 3 Float))
     (dx' (Tensor 2 Float))
     (db' (Tensor 1 Float)))
    |}];
  let push = Fox.jit (Fox.jvp Named.affine) in
  let ~value:primal, ~tangent = push ~bias x ~scale ~tangents in
  print_s [%message (primal : Value.t) (tangent : Value.t)];
  [%expect {|
    ((primal  (Tensor 10 Float))
     (tangent (Tensor 12 Float)))
    |}];
  let ~value:primal, ~tangent =
    eval ~f:(fun () -> (Fox.jvp Named.affine [@fox]) ~bias x ~scale ~tangents)
  in
  print_s [%message (primal : Value.t) (tangent : Value.t)];
  [%expect {|
    ((primal  (Tensor 10 Float))
     (tangent (Tensor 12 Float)))
    |}];
  let pull = Fox.jit (Fox.vjp Named.affine) in
  let ~value:primal, ~cotangent:(~scale:ds, dx, ~bias:db) =
    pull ~scale x ~bias ~cotangents:seed
  in
  print_s [%message (primal : Value.t) (ds : Value.t) (dx : Value.t) (db : Value.t)];
  [%expect
    {|
    ((primal (Tensor 10 Float))
     (ds     (Tensor 6  Float))
     (dx     (Tensor 4  Float))
     (db     (Tensor 2  Float)))
    |}];
  let packed = Fox.jit_uncurried (Fox.jvp Named.affine) in
  let ~value:_, ~tangent:tangent' = packed ((~scale, x, ~bias), tangents) in
  print_s [%message (tangent' : Value.t)];
  [%expect {| (tangent' (Tensor 12 Float)) |}]
;;

let%expect_test "differentiate a labelled gradient with a direction" =
  let scale, x, bias = Value.of_float 2., Value.of_float 3., Value.of_float 4. in
  let tangents = ~scale, x, ~bias in
  let push = Fox.jit (Fox.jvp (Fox.grad Named.affine)) in
  let ~value:_, ~tangent:(~scale:ds, dx, ~bias:db) = push ~scale x ~bias ~tangents in
  print_s [%message (ds : Value.t) (dx : Value.t) (db : Value.t)];
  [%expect
    {|
    ((ds (Tensor 3 Float))
     (dx (Tensor 2 Float))
     (db (Tensor 0 Float)))
    |}]
;;

let%expect_test "a JVP preserves the labels of the value and gradient it differentiates" =
  let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
  let push = Fox.jit (Fox.jvp (Fox.grad_and_value square)) in
  let ~value:(~value:y, ~gradient:g), ~tangent:(~value:dy, ~gradient:dg) =
    push (Value.of_float 3.) ~tangents:(Value.of_float 2.)
  in
  print_s [%message (y : Value.t) (g : Value.t) (dy : Value.t) (dg : Value.t)];
  [%expect
    {|
    ((y  (Tensor 9  Float))
     (g  (Tensor 6  Float))
     (dy (Tensor 12 Float))
     (dg (Tensor 4  Float)))
    |}]
;;

let%expect_test "an inline objective captures the batch and binds its own dimensions" =
  let%fox step (model : Model.t) (x : (Value.t[@shape [ n; m ]])) (y : Value.t)
    : value:(Value.t[@shape []]) * gradient:Model.t
    =
    let run =
      Fox.grad_and_value
        [%fox
          fun [@name "objective"] ~(params : Model.t) : Value.t ->
            let weights : (Value.t[@shape [ features ]]) = params.w in
            (loss [@fox]) { params with w = weights } x y]
    in
    (run [@fox]) ~params:model
  in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let ~value, ~gradient:grad =
    Fox.jit step model (matrix [ [ 1.; 0. ] ]) (vector [ 2. ])
  in
  print_s [%message (value : Value.t) (grad.w : Value.t) (grad.bias : Value.t)];
  [%expect
    {|
    ((value (Tensor 1 Float))
     (grad.w (Tensor (2 0) (dims (2)) (type_ Float)))
     (grad.bias (Tensor 2 Float)))
    |}]
;;

let%expect_test "inline Fox functions use an explicit name or a source location" =
  let f =
    [%fox
      fun [@name "pairs"] [@requires n mod size = 0] (size : (int[@static]))
        (x : (Value.t[@shape [ n ]]))
        : Value.t ->
        Value.sum x]
  in
  let grad = Fox.grad (f 2) in
  print_s [%sexp ((Fox.Fn.signature grad).name : string)];
  [%expect {| "grad pairs" |}];
  require_does_raise (fun () -> Fox.jit grad (vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function grad pairs"
     ("Fox requirement failed"
       (lhs (
         Mod
         (Var   n)
         (Const 2)))
       (relation Equal)
       (rhs (Const 0))
       (left  1)
       (right 0)))
    |}];
  let unnamed = fun%fox (x : (Value.t[@shape []])) : Value.t -> x in
  require_does_raise ~hide_positions:true (fun () -> Fox.Fn.call unnamed (vector [ 1. ]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function test/test_fn.ml:LINE:COL"
     ("Fox rank mismatch"
       (path x)
       (prefix   ())
       (expected ())
       (actual (1))))
    |}]
;;

let%expect_test "val%fox exposes curried calls and AD over an abstract model" =
  let module M = Signature_model in
  let w = vector [ 2.; 3. ] in
  let model = M.create w in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 1.; 2. ] in
  let model = M.t_of_tree (Fox.Spec.tree_of_t M.fox_spec model) in
  show (eval ~f:(fun () -> (M.run [@fox]) model ~x));
  [%expect {| (Tensor (2 3) (dims (2)) (type_ Float)) |}];
  show (Fox.jit_uncurried M.run (model, ~x));
  [%expect {| (Tensor (2 3) (dims (2)) (type_ Float)) |}];
  let run = Fox.jit (Fox.grad_and_value M.loss) in
  let partial = run ~x in
  let ~value:loss, ~gradient:(dm, ~x:dx, dy) = partial model y in
  print_s [%message (loss : Value.t)];
  show (M.weights dm);
  print_s [%message (dx : Value.t) (dy : Value.t)];
  [%expect
    {|
    (loss (Tensor 2 Float))
    (Tensor (2 2) (dims (2)) (type_ Float))
    ((dx (
       Tensor
       ((4 6)
        (4 6))
       (dims (2 2))
       (type_ Float)))
     (dy (Tensor (-2 -2) (dims (2)) (type_ Float))))
    |}];
  let ~value:_, ~tangent = Fox.jit (Fox.jvp M.run) model ~x ~tangents:(model, ~x) in
  print_s [%message (tangent : Value.t)];
  [%expect {| (tangent (Tensor (4 6) (dims (2)) (type_ Float))) |}];
  let ~value:_, ~cotangent:(dm, ~x:_) = Fox.jit (Fox.vjp M.run) model ~x ~cotangents:y in
  show (M.weights dm);
  [%expect {| (Tensor (1 2) (dims (2)) (type_ Float)) |}];
  require_does_raise (fun () -> Fox.jit M.run model ~x:(matrix [ [ 1. ] ]));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function run" (
      "Fox shape mismatch"
      (path x)
      (axis 1)
      (dim (Var features))
      (expected 2)
      (actual   1)))
    |}]
;;

let%expect_test "val%fox preserves statics, dimension renaming, and labelled tuple inputs"
  =
  let module M = Signature_model in
  let left = vector [ 1.; 2. ] in
  let right = vector [ 3. ] in
  let a, b = Fox.jit M.swap (~left, ~right) in
  print_s [%message (a : Value.t) (b : Value.t)];
  [%expect
    {|
    ((a (Tensor (3) (dims (1)) (type_ Float)))
     (b (Tensor (1 2) (dims (2)) (type_ Float))))
    |}];
  let pairs = Fox.jit (M.chunk ~size:2) in
  show (pairs left);
  [%expect {| (Tensor ((1 2)) (dims (1 2)) (type_ Float)) |}];
  show (Fox.jit (M.reshape ~dims:(1, 2)) left);
  [%expect {| (Tensor ((1 2)) (dims (1 2)) (type_ Float)) |}];
  require_does_raise (fun () -> pairs right);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function chunk" (
      "Fox requirement failed"
      (lhs (
        Mod
        (Var   length)
        (Const 2)))
      (relation Equal)
      (rhs (Const 0))
      (left  1)
      (right 0)))
    |}];
  show (Fox.jit (M.scale 2) left);
  [%expect {| (Tensor (2 4) (dims (2)) (type_ Float)) |}]
;;

let%expect_test "Fox JIT preserves Float32 gradients and the requested result location" =
  let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
  let input = Value.of_float32 3.0s in
  let grad = Fox.grad square in
  let device = Fox.jit grad input in
  let host = Fox.jit_uncurried ~result:`Host grad input in
  print_s [%message (Fox_jit.is_device host : bool) (Fox_jit.is_device device : bool)];
  print_s [%message (host : Value.t) (device : Value.t)];
  [%expect
    {|
    (("Fox_jit.is_device host"   false)
     ("Fox_jit.is_device device" true))
    ((host   (Tensor 6 Float32))
     (device (Tensor 6 Float32)))
    |}]
;;

let%expect_test "linear preserves zero or more leading axes across tracing and AD" =
  let linear = Signature_model.linear in
  let h = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let b = vector [ 1.; 2.; 3. ] in
  let run = Fox.jit linear ~h ~b in
  let tensor dims data =
    Tensor.of_list Float data |> Tensor.reshape ~dims |> Value.of_tensor
  in
  let x = vector [ 1.; 2. ] in
  show (run x);
  [%expect {| (Tensor (10 14 18) (dims (3)) (type_ Float)) |}];
  show (run (matrix [ [ 1.; 2. ] ]));
  [%expect {| (Tensor ((10 14 18)) (dims (1 3)) (type_ Float)) |}];
  let inputs = [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ] in
  let outputs = [ 10.; 14.; 18.; 20.; 28.; 36.; 30.; 42.; 54.; 40.; 56.; 72. ] in
  let x = tensor [: 2; 2; 2 :] inputs in
  let expected = tensor [: 2; 2; 3 :] outputs in
  show (eval ~f:(fun () -> (linear [@fox]) ~h ~b x));
  [%expect
    {|
    (Tensor
      (((10 14 18) (20 28 36))
       ((30 42 54) (40 56 72)))
      (dims (2 2 3))
      (type_ Float))
    |}];
  show (run x);
  [%expect
    {|
    (Tensor
      (((10 14 18) (20 28 36))
       ((30 42 54) (40 56 72)))
      (dims (2 2 3))
      (type_ Float))
    |}];
  show (run (tensor [: 2; 1; 2; 2 :] inputs));
  [%expect
    {|
    (Tensor
      ((((10 14 18) (20 28 36)))
       (((30 42 54) (40 56 72))))
      (dims (2 1 2 3))
      (type_ Float))
    |}];
  let tangents = ~h, ~b, Value.of_tensor (Tensor.zeros ~dims:(Value.dims x)) in
  let ~value:_, ~tangent = Fox.jit (Fox.jvp linear) ~h ~b x ~tangents in
  print_s [%message (tangent : Value.t)];
  [%expect
    {|
    (tangent (
      Tensor
      (((10 14 18) (20 28 36))
       ((30 42 54) (40 56 72)))
      (dims (2 2 3))
      (type_ Float)))
    |}];
  let cotangents = tensor [: 2; 2; 3 :] (List.init 12 ~f:(fun _ -> 1.)) in
  let ~value:y, ~cotangent:(~h:dh, ~b:db, dx) =
    Fox.jit (Fox.vjp linear) ~h ~b x ~cotangents
  in
  print_s [%message (y : Value.t) (dh : Value.t) (db : Value.t) (dx : Value.t)];
  [%expect
    {|
    ((y (
       Tensor
       (((10 14 18) (20 28 36))
        ((30 42 54) (40 56 72)))
       (dims (2 2 3))
       (type_ Float)))
     (dh (
       Tensor
       ((16 16 16)
        (20 20 20))
       (dims (2 3))
       (type_ Float)))
     (db (Tensor (4 4 4) (dims (3)) (type_ Float)))
     (dx (
       Tensor
       (((6 15) (6 15))
        ((6 15) (6 15)))
       (dims (2 2 2))
       (type_ Float))))
    |}];
  require_does_raise (fun () -> run (Value.of_float 1.));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function linear" (
      "Fox rank mismatch"
      (path x)
      (prefix (axes))
      (expected ((Var k)))
      (actual ())))
    |}];
  require_does_raise (fun () -> run expected);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function linear" (
      "Fox shape mismatch"
      (path x)
      (axis 2)
      (dim (Var k))
      (expected 2)
      (actual   3)))
    |}]
;;

let%expect_test "prefixes are shared across inputs and checked on intermediates and \
                 outputs"
  =
  let%fox same
    (x : (Value.t[@shape leading @ [ n ]]))
    (_ : (Value.t[@shape leading @ [ m ]]))
    : (Value.t[@shape leading @ [ n ]])
    =
    x
  in
  let single_row = matrix [ [ 1.; 2. ] ] in
  let matrix = matrix [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  let v = vector [ 1.; 2. ] in
  require_does_raise (fun () -> Fox.Fn.call same (matrix, v));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function same" (
      "Fox shape prefix mismatch"
      (path   arg2)
      (prefix leading)
      (expected (2))
      (actual ())))
    |}];
  require_does_raise (fun () -> Fox.Fn.call same (matrix, single_row));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function same" (
      "Fox shape prefix mismatch"
      (path   arg2)
      (prefix leading)
      (expected (2))
      (actual   (1))))
    |}];
  let%fox wrong (x : (Value.t[@shape leading @ [ n ]]))
    : (Value.t[@shape leading @ [ n ]])
    =
    Value.reshape x ~dims:[: 1; 2; 2 :]
  in
  require_does_raise (fun () -> Fox.jit wrong matrix);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function wrong" (
      "Fox shape prefix mismatch"
      (path   output)
      (prefix leading)
      (expected (2))
      (actual (1 2))))
    |}];
  let%fox intermediate (x : (Value.t[@shape leading @ [ n ]])) : Value.t =
    let flat : (Value.t[@shape leading @ [ n * 2 ]]) = Value.reshape x ~dims:[: -1 :] in
    flat
  in
  require_does_raise (fun () -> Fox.jit intermediate matrix);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function intermediate"
     ("Fox shape prefix mismatch"
       (path   flat)
       (prefix leading)
       (expected (2))
       (actual ())))
    |}];
  let%fox unbound (x : Value.t) : (Value.t[@shape leading]) = x in
  require_does_raise (fun () -> Fox.Fn.call unbound v);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function unbound" (
      "Unbound shape prefix"
      (path   output)
      (prefix leading)))
    |}]
;;

let%expect_test "whole shapes include scalars and can bind across record fields" =
  let module Pair = struct
    type t =
      { x : Value.t [@shape axes]
      ; y : Value.t [@shape axes @ [ n ]]
      }
    [@@deriving fox]
  end
  in
  let%fox select ({ x; _ } : Pair.t) : (Value.t[@shape axes]) = x in
  let scalar = Value.of_float 2. in
  let v = vector [ 3.; 4. ] in
  let m = matrix [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  let run = Fox.jit select in
  show (run { x = scalar; y = v });
  [%expect {| (Tensor 2 Float) |}];
  show (run { x = v; y = m });
  [%expect {| (Tensor (3 4) (dims (2)) (type_ Float)) |}];
  require_does_raise (fun () -> run { x = scalar; y = m });
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function select" (
      "Fox shape prefix mismatch"
      (path   arg1.y)
      (prefix axes)
      (expected ())
      (actual (2))))
    |}]
;;

let%expect_test "optional trees preserve nested absence without allocating dummy tensors" =
  let spec = Fox.Spec.option (Fox.Spec.option Fox.Spec.value) in
  let round_trip input =
    let tree = Fox.Spec.tree_of_t spec input in
    let def = Value_tree.to_def tree in
    let leaves = Value_tree.Def.length def in
    let result =
      Value_tree.unflatten (Value_tree.flatten tree) ~def |> Fox.Spec.t_of_tree spec
    in
    print_s [%message (leaves : int) (result : Value.t option option)]
  in
  round_trip None;
  [%expect {| ((leaves 0) (result ())) |}];
  round_trip (Some None);
  [%expect {| ((leaves 0) (result (()))) |}];
  round_trip (Some (Some (Value.of_float 1.)));
  [%expect {| ((leaves 1) (result (((Tensor 1 Float))))) |}]
;;

let%expect_test "optional statics specialize once and optional tensors vary per call" =
  let f = Signature_model.weighted_sum 2 in
  let x = vector [ 2.; 3. ] in
  let weights = vector [ 4.; 5. ] in
  let run = Fox.jit f in
  show (run x);
  [%expect {| (Tensor 10 Float) |}];
  let weighted = run ~weights in
  show (weighted x);
  [%expect {| (Tensor 46 Float) |}];
  show (run ?weights:None x);
  [%expect {| (Tensor 10 Float) |}];
  show (run ~weights:x x);
  [%expect {| (Tensor 26 Float) |}];
  show (Fox.jit_uncurried f (~weights:None, x));
  [%expect {| (Tensor 10 Float) |}];
  show (Fox.jit_uncurried f (~weights:(Some weights), x));
  [%expect {| (Tensor 46 Float) |}];
  let short = vector [ 3. ] in
  require_does_raise (fun () -> run short);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function weighted_sum"
     ("Fox requirement failed"
       (lhs (Var n))
       (relation Equal)
       (rhs (Const 2))
       (left  1)
       (right 2)))
    |}];
  require_does_raise (fun () -> run ~weights:short x);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function weighted_sum"
     ("Fox requirement failed"
       (lhs (Var n))
       (relation Equal)
       (rhs (Const 2))
       (left  1)
       (right 2)))
    |}];
  let one = Fox.jit (Signature_model.weighted_sum ~size:1 2) in
  show (one short);
  [%expect {| (Tensor 6 Float) |}]
;;

let%expect_test "optional defaults run once per specialization and can be forwarded" =
  let defaults = ref 0 in
  let default () =
    Int.incr defaults;
    true
  in
  let%fox offset
    ?(enabled : (bool[@static]) = default ())
    (amount : (int[@static]))
    (x : Value.t)
    : Value.t
    =
    if enabled then Value.add x (Value.of_float (Float.of_int amount)) else x
  in
  let make ?enabled amount = offset ?enabled amount in
  let f = make 1 in
  print_s [%message "" ~defaults:(!defaults : int)];
  [%expect {| (defaults 1) |}];
  let call f = eval ~f:(fun () -> (f [@fox]) (Value.of_float 2.)) in
  show (call f);
  [%expect {| (Tensor 3 Float) |}];
  show (call f);
  [%expect {| (Tensor 3 Float) |}];
  show (call (make ~enabled:false 1));
  [%expect {| (Tensor 2 Float) |}];
  print_s [%message "" ~defaults:(!defaults : int)];
  [%expect {| (defaults 1) |}]
;;

let%expect_test "optional gradient leaves and tangent seeds follow the primal tree" =
  let f = Signature_model.weighted_sum 2 in
  let x = vector [ 2.; 3. ] in
  let weights = vector [ 4.; 5. ] in
  let ones = vector [ 1.; 1. ] in
  let run = Fox.jit (Fox.grad_and_value f) in
  let ~value:y, ~gradient:(~weights:dw, dx) = run x in
  print_s [%message (y : Value.t)];
  print_s [%message (dw : Value.t option)];
  print_s [%message (dx : Value.t)];
  [%expect
    {|
    (y (Tensor 10 Float))
    (dw ())
    (dx (Tensor (2 2) (dims (2)) (type_ Float)))
    |}];
  let ~value:y, ~gradient:(~weights:dw, dx) = run ~weights x in
  print_s [%message (y : Value.t)];
  show (Option.value_exn dw);
  print_s [%message (dx : Value.t)];
  [%expect
    {|
    (y (Tensor 46 Float))
    (Tensor (4 6) (dims (2)) (type_ Float))
    (dx (Tensor (8 10) (dims (2)) (type_ Float)))
    |}];
  let ~weights:dw', dx' = eval ~f:(fun () -> (Fox.grad f [@fox]) ~weights x) in
  show (Option.value_exn dw');
  print_s [%message (dx' : Value.t)];
  [%expect
    {|
    (Tensor (4 6) (dims (2)) (type_ Float))
    (dx' (Tensor (8 10) (dims (2)) (type_ Float)))
    |}];
  let push = Fox.jit (Fox.jvp f) in
  let ~value:_, ~tangent:dy = push x ~tangents:(~weights:None, ones) in
  print_s [%message (dy : Value.t)];
  [%expect {| (dy (Tensor 4 Float)) |}];
  let ~value:_, ~tangent:dy = push ~weights x ~tangents:(~weights:(Some ones), ones) in
  print_s [%message (dy : Value.t)];
  [%expect {| (dy (Tensor 28 Float)) |}];
  require_does_raise (fun () -> push ~weights x ~tangents:(~weights:None, ones));
  [%expect
    {|
    (Invalid_argument
     "Fox.jvp: primals and tangents must have matching shapes and types")
    |}];
  let pull = Fox.jit (Fox.vjp f) in
  let ~value:_, ~cotangent:(~weights:dw, dx) =
    pull ~weights x ~cotangents:(Value.of_float 2.)
  in
  show (Option.value_exn dw);
  print_s [%message (dx : Value.t)];
  [%expect
    {|
    (Tensor (8 12) (dims (2)) (type_ Float))
    (dx (Tensor (16 20) (dims (2)) (type_ Float)))
    |}]
;;

let%expect_test "stack host records without changing token or scalar precision" =
  let module Sample = struct
    type t =
      { tokens : Value.t [@shape [ n ]]
      ; rate : Value.t [@shape []]
      }
    [@@deriving fox, sexp_of]
  end
  in
  let sample tokens ~rate : Sample.t =
    { tokens = Value.indices tokens; rate = Value.of_float ~type_:Float32 rate }
  in
  let a = sample [: 4; 7 :] ~rate:0.5 in
  let b = sample [: 2; 3 :] ~rate:0.25 in
  let stack = Fox.stack_host (module Sample) in
  print_s [%sexp (stack [: a; b :] : Sample.t)];
  [%expect
    {|
    ((tokens (
       Tensor
       ((4 7)
        (2 3))
       (dims (2 2))
       (type_ Int64)))
     (rate (Tensor (0.5 0.25) (dims (2)) (type_ Float32))))
    |}];
  require_does_raise (fun () -> stack [: a; sample [: 2 :] ~rate:0. :]);
  [%expect
    {|
    ("Fox.stack_host: input trees, shapes and types must agree"
     (index 1)
     (expected (
       Node (
         (rate (Leaf ((dims ()) (type_ Float32))))
         (tokens (Leaf ((dims (2)) (type_ Int64)))))))
     (actual (
       Node (
         (rate (Leaf ((dims ()) (type_ Float32))))
         (tokens (Leaf ((dims (1)) (type_ Int64))))))))
    |}];
  let device = Fox_jit.device_put a.tokens in
  require_does_raise (fun () -> stack [: a; { b with tokens = device } :]);
  Fox_jit.release device;
  [%expect {| (Invalid_argument "Fox.stack_host: expected a host value") |}]
;;

let%expect_test "stack copies even zero-sized tensors and slices" =
  let show tensors = print_s [%sexp (Tensor.stack tensors : Tensor.t)] in
  let rows = Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  let row i = Tensor.left_slice rows ~indices:[: i :] in
  show [: row 1; row 0 :];
  [%expect {|
    ((3 4)
     (1 2))
    |}];
  let empty = Tensor.of_list Bool [] in
  let result = Tensor.stack [: empty; empty :] in
  print_s [%sexp (Tensor.shape result : Shape.t)];
  [%expect {| ((dims (2 0)) (type_ Bool)) |}];
  let rounded x = Tensor.of_float ~type_:Bfloat16 x in
  show [: rounded 3.5; rounded (-2.) :];
  [%expect {| (3.5 -2) |}];
  require_does_raise (fun () -> show [::]);
  [%expect {| (Invalid_argument "Tensor.stack: expected at least one tensor") |}];
  require_does_raise (fun () -> show [: rounded 3.5; Tensor.of_float 3.5 :]);
  [%expect {| (Invalid_argument "Tensor.stack: tensor types must agree") |}]
;;

let%expect_test "requirements guard arithmetic on inputs and VJP cotangents" =
  let%fox pair_width
    ~(size : (int[@static]))
    ~(values : (Value.t[@shape [ length ]]))
    ~(weights : (Value.t[@shape [ length / size ]]))
    : (Value.t[@shape []])
    =
    Value.add (Value.sum values) (Value.sum weights)
      [@@requires size > 0 && length mod size = 0]
  in
  let values = vector [ 1.; 2.; 3.; 4. ] in
  let weights = vector [ 1.; 2. ] in
  require_does_raise (fun () -> Fox.jit (pair_width ~size:0) ~values ~weights);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function pair_width"
     ("Fox requirement failed"
       (lhs (Const 0))
       (relation Greater)
       (rhs (Const 0))
       (left  0)
       (right 0)))
    |}];
  let pull size cotangents =
    Fox.jit (Fox.vjp (Signature_model.chunk ~size)) values ~cotangents
  in
  require_does_raise (fun () -> pull 0 (matrix [ [ 1. ] ]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function vjp chunk"
     ("Fox requirement failed"
       (lhs (Const 0))
       (relation Greater)
       (rhs (Const 0))
       (left  0)
       (right 0)))
    |}];
  require_does_raise (fun () -> pull 3 (matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ]));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function vjp chunk"
     ("Fox requirement failed"
       (lhs (
         Mod
         (Var   length)
         (Const 3)))
       (relation Equal)
       (rhs (Const 0))
       (left  1)
       (right 0)))
    |}];
  let ~value:_, ~cotangent = pull 2 (matrix [ [ 4.; 3. ]; [ 2.; 1. ] ]) in
  show cotangent;
  [%expect {| (Tensor (4 3 2 1) (dims (4)) (type_ Float)) |}]
;;
