open! Core
open! Fox_core

let vector xs = Tensor.of_list Float xs |> Value.of_tensor
let matrix xs = Tensor.of_list2_exn Float xs |> Value.of_tensor

let expect_value v expected =
  [%test_eq: string] (Value.to_string v) (Value.to_string expected)
;;

let expect_error f words =
  match Or_error.try_with f with
  | Ok _ -> failwith "expected an error"
  | Error e ->
    let message = Error.to_string_hum e in
    List.iter words ~f:(fun substring ->
      if not (String.is_substring message ~substring) then failwith message)
;;

let%test_unit "function transformations retain the dictionaries and shape contract" =
  let input = Fox.Spec.tensor [ Var "n" ] in
  let f =
    Fox.Fn.create ~name:"norm" ~input ~output:Fox.Spec.scalar (fun x ->
      Value.sum (Value.mul x x))
  in
  let x = vector [ 2.; 3. ] in
  let dx = vector [ 4.; 6. ] in
  let y, g = Fox.jit (Fox.grad_and_value f) x in
  expect_value y (Value.of_float 13.);
  expect_value g dx;
  let _, tangent = Fox.jit (Fox.jvp f) x ~tangents:(vector [ 1.; 1. ]) in
  expect_value tangent (Value.of_float 10.);
  let _, cotangent = Fox.jit (Fox.vjp f) x ~cotangents:(Value.of_float 2.) in
  expect_value cotangent (vector [ 8.; 12. ]);
  expect_error
    (fun () -> Fox.jit (Fox.jvp f) x ~tangents:(vector [ 1. ]))
    [ "Fox shape mismatch" ];
  let trace = Fox.Fn.trace f ~in_tree_def:(Value.tree_def ~dims:[: 7 :]) in
  [%test_eq: Shape.t list]
    (Value_tree.Def.flatten trace.out_tree_def)
    [ { dims = [::]; type_ = T Float } ]
;;

let%test_unit "later arguments bind dimensions before arithmetic is evaluated" =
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
  expect_value (call x) x;
  expect_error
    (fun () -> call (vector [ 1. ]))
    [ "flatten"; "Fox shape mismatch"; "expected"; "actual" ]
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

let%fox predict ({ w; bias } : Model.t) (x : (Value.t[@shape [ batch; features ]]))
  : (Value.t[@shape [ batch ]])
  =
  let y = Value.matmul x w in
  Value.add y (Value.broadcast bias ~dims:(Value.dims y))
;;

let%test_unit "destructured records keep their input contracts and gradient structure" =
  let objective =
    fun%fox ~model:({ w; bias } : Model.t) (x : (Value.t[@shape [ features ]])) : Value.t ->
    Value.add (Value.sum (Value.mul w x)) bias
  in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = vector [ 4.; 5. ] in
  let with_model = Fox.jit (Fox.grad objective) ~model in
  let ~model:dm, dx = with_model x in
  expect_value dm.w x;
  expect_value dm.bias (Value.of_float 1.);
  expect_value dx model.w;
  let bad = { model with bias = x } in
  expect_error
    (fun () -> Fox.jit objective ~model:bad x)
    [ "path model.bias"; "rank mismatch" ];
  expect_error
    (fun () -> Fox.jit predict bad (matrix [ [ 1.; 2. ] ]))
    [ "path arg1.bias"; "rank mismatch" ]
;;

let%test_unit "a whole-pattern alias names even the fields omitted by the pattern" =
  let%fox total ({ w; _ } as params : Model.t) : Value.t =
    Value.add (Value.sum w) params.bias
  in
  let bad : Model.t = { w = vector [ 2.; 3. ]; bias = vector [ 1. ] } in
  expect_error (fun () -> Fox.Fn.call total bad) [ "path params.bias"; "rank mismatch" ]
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

let%test_unit "record gradients, nested calls, and fresh bindings on every trace" =
  let%fox train_step (model : Model.t) (x : Value.t) (y : Value.t) : Value.t * Model.t =
    let%fox objective (params : Model.t) : Value.t = (loss [@fox]) params x y in
    (Fox.grad_and_value objective [@fox]) model
  in
  let run = Fox.jit train_step in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let value, grad = run model x y in
  expect_value value (Value.of_float 5.);
  expect_value grad.w (vector [ 2.; 4. ]);
  expect_value grad.bias (Value.of_float 6.);
  let value, grad = run model (matrix [ [ 1.; 1. ]; [ 1.; 0. ] ]) (vector [ 4.; 1. ]) in
  expect_value value (Value.of_float 8.);
  expect_value grad.w (vector [ 8.; 4. ]);
  let value, grad = run model (matrix [ [ 1.; 1. ] ]) (vector [ 3. ]) in
  expect_value value (Value.of_float 9.);
  expect_value grad.w (vector [ 6.; 6. ]);
  expect_error (fun () -> run model x (vector [ 3. ])) [ "loss"; "batch"; "path y" ];
  expect_error
    (fun () -> run { model with bias = y } x y)
    [ "model.bias"; "rank mismatch" ];
  expect_error
    (fun () -> run model (matrix [ [ 1. ]; [ 2. ] ]) y)
    [ "features"; "path x" ];
  let v, grad = run model x y in
  expect_value v (Value.of_float 5.);
  expect_value grad.bias (Value.of_float 6.)
;;

let%test_unit "the gradient has the full input structure and shape contract" =
  let grad = Fox.grad loss in
  let schema spec = Fox.Spec.Schema.sexp_of_t (Fox.Spec.schema spec) in
  [%test_eq: Sexp.t] (schema (Fox.Fn.output grad)) (schema (Fox.Fn.input loss));
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let dm, dx, dy = Fox.jit (Fox.grad loss) model x y in
  expect_value dm.w (vector [ 2.; 4. ]);
  expect_value dm.bias (Value.of_float 6.);
  expect_value dx (matrix [ [ 4.; 6. ]; [ 8.; 12. ] ]);
  expect_value dy (vector [ -2.; -4. ]);
  let dm', dx', dy' = Fox.jit_uncurried grad (model, x, y) in
  expect_value dm'.w dm.w;
  expect_value dm'.bias dm.bias;
  expect_value dx' dx;
  expect_value dy' dy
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

let%test_unit "static parameters, arithmetic, and checks before and after the body" =
  let a = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let flat = Fox.jit flatten a in
  expect_value flat (vector [ 1.; 2.; 3.; 4.; 5.; 6. ]);
  expect_value (Fox.jit (chunk 3) flat) a;
  expect_error (fun () -> Fox.jit (chunk 4) flat) [ "chunk"; "requirement failed" ];
  expect_error (fun () -> Fox.jit (chunk 0) flat) [ "chunk"; "Invalid dimension" ];
  expect_error (fun () -> Fox.jit wrong a) [ "wrong"; "output"; "shape mismatch" ]
;;

let%fox multiply (x : Value.t) (y : Value.t) : Value.t = Value.mul x y

let%test_unit "JIT defaults to curried positional arguments with a tupled alternative" =
  let run = Fox.jit multiply in
  let run_tuple = Fox.jit_uncurried multiply in
  let x, y = Value.of_float 2., Value.of_float 3. in
  let twice = run x in
  expect_value (twice y) (Value.of_float 6.);
  expect_value (twice y) (run_tuple (x, y))
;;

let%test_unit "optional shapes and scalar results for gradients" =
  let x, y = Value.of_float 7., Value.of_float 3. in
  let%fox fixed_x (v : Value.t) : Value.t = Fox.Fn.call multiply (x, v) in
  expect_value (eval ~f:(fun () -> Fox.Fn.call (Fox.grad fixed_x) y)) x;
  let v = vector [ 1.; 2. ] in
  expect_error (fun () -> Fox.jit (Fox.grad multiply) v v) [ "float scalar" ]
;;

let%fox affine (x : Value.t) ((scale, bias) : Value.t * Value.t) : Value.t =
  Value.O.((x * scale) + bias)
;;

let%test_unit "a local objective can differentiate two inputs and capture a third" =
  let%fox gradients (x : Value.t) (params : Value.t * Value.t) : Value.t * Value.t =
    let scale, bias = params in
    let%fox objective (x : Value.t) (bias : Value.t) : Value.t =
      (affine [@fox]) x (scale, bias)
    in
    (Fox.grad objective [@fox]) x bias
  in
  let run = Fox.jit gradients in
  List.iter [ 3.; 5. ] ~f:(fun scale ->
    let dx, dbias = run (Value.of_float 2.) (Value.of_float scale, Value.of_float 1.) in
    expect_value dx (Value.of_float scale);
    expect_value dbias (Value.of_float 1.))
;;

let%test_unit "local Fox captures are fixed per trace unless retracing is requested" =
  let scale = ref (Value.of_float 3.) in
  let%fox scaled (x : Value.t) : Value.t = Value.mul x !scale in
  let f = Fox.grad_and_value scaled in
  let cached = Fox.jit f in
  let fresh = Fox.jit ~retrace:true f in
  let packed = Fox.jit_uncurried ~retrace:true f in
  let check run x factor =
    let y, dx = run (Value.of_float x) in
    expect_value y (Value.of_float (x *. factor));
    expect_value dx (Value.of_float factor)
  in
  List.iter [ cached; fresh; packed ] ~f:(fun run -> check run 2. 3.);
  scale := Value.of_float 5.;
  check cached 4. 3.;
  check fresh 4. 5.;
  check packed 4. 5.
;;

let%test_unit "absent and present optional arguments cache separate traces" =
  let traces = ref 0 in
  let%fox add ?(bias : Value.t option) (x : Value.t) : Value.t =
    Int.incr traces;
    match bias with
    | None -> x
    | Some bias -> Value.add x bias
  in
  let run = Fox.jit add in
  let x = Value.of_float 2. in
  expect_value (run x) x;
  expect_value (run ~bias:x x) (Value.of_float 4.);
  expect_value (run ~bias:(Value.of_float 5.) x) (Value.of_float 7.);
  expect_value (run x) x;
  [%test_eq: int] !traces 2
;;

let%test_unit "a nested Fox function can capture an outer differentiation input" =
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
  expect_value dw x;
  expect_value dx weights;
  expect_error
    (fun () -> run weights (vector [ 1. ]))
    [ "dot"; "path x"; "shape mismatch" ]
;;

let%test_unit "an outer gradient can differentiate a capture of the inner gradient" =
  let%fox slope (scale : Value.t) : Value.t =
    let%fox scaled (x : Value.t) : Value.t = Value.mul scale x in
    Fox.Fn.call (Fox.grad scaled) (Value.of_float 2.)
  in
  let value, derivative = Fox.jit (Fox.grad_and_value slope) (Value.of_float 3.) in
  expect_value value (Value.of_float 3.);
  expect_value derivative (Value.of_float 1.)
;;

type alias = Value.t

let%fox custom (x : (alias[@fox.spec Fox.Spec.scalar])) : Value.t = x

let%fox split (x : (Value.t[@shape [ n ]]))
  : (Value.t[@shape [ n ]]) * (Value.t[@shape []])
  =
  x, Value.sum x
;;

let%test_unit "custom dictionaries, tuple results and inspectable signatures" =
  let v = vector [ 4.; 5. ] in
  expect_error (fun () -> Fox.Fn.call custom v) [ "custom"; "rank mismatch" ];
  let x, y = Fox.jit split v in
  expect_value x v;
  expect_value y (Value.of_float 9.);
  let output = Fox.Fn.output split in
  let x', y' = Fox.Spec.t_of_tree output (Fox.Spec.tree_of_t output (x, y)) in
  expect_value x' x;
  expect_value y' y;
  match Fox.Fn.signature split with
  | { name = "split"
    ; input = Named ("x", Tensor (Some [ Var "n" ]))
    ; output = Node _
    ; requires = []
    } -> ()
  | _ -> failwith "lost signature"
;;

let%test_unit "input contracts fail before the body runs" =
  let called = ref false in
  let f =
    Fox.Fn.create
      ~name:"bad"
      ~input:(Fox.Spec.tensor [ Var "n" ])
      ~output:Fox.Spec.value
      ~requires:[ Mul (Const Int.max_value, Var "n"), Const 0 ]
      (fun x ->
        called := true;
        x)
  in
  expect_error
    (fun () -> Fox.Fn.call f (vector [ 1.; 2. ]))
    [ "bad"; "Invalid dimension" ];
  assert (not !called);
  let unbound =
    Fox.Fn.create
      ~name:"unbound"
      ~input:Fox.Spec.value
      ~output:(Fox.Spec.tensor [ Var "unknown" ])
      Fn.id
  in
  expect_error
    (fun () -> Fox.Fn.call unbound (vector [ 1. ]))
    [ "Unbound dimension"; "unknown" ]
;;

let%test_unit "an intermediate check can fail before a valid scalar output" =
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
  let mismatch =
    [ "reduce"; "path hidden"; "axis 0"; "batch"; "expected 2"; "actual 3" ]
  in
  expect_error (fun () -> trace [: 2; 3 :]) mismatch;
  [%test_eq: int] !calls 2;
  let x = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  expect_error (fun () -> eval ~f:(fun () -> (reduce [@fox]) x)) mismatch;
  expect_error (fun () -> Fox.jit reduce x) mismatch
;;

let%test_unit "a nested binding gets fresh dimensions and the continuation keeps its own" =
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
  expect_value (Fox.jit outer x) (Value.of_float 42.)
;;

let%test_unit "intermediate dimensions use the static parameter despite shadowing" =
  let%fox blocks ~(width : (int[@static])) ~(x : (Value.t[@shape [ n ]])) : Value.t =
    let width = 2 in
    let h : (Value.t[@shape [ n / width; width ]]) =
      Value.reshape x ~dims:[: -1; width :]
    in
    h
  in
  let x = vector [ 1.; 2.; 3.; 4. ] in
  let y = eval ~f:(fun () -> (blocks ~width:2 [@fox]) ~x) in
  expect_value y (matrix [ [ 1.; 2. ]; [ 3.; 4. ] ]);
  let run = Fox.jit (blocks ~width:4) in
  expect_error (fun () -> run ~x) [ "blocks"; "path h"; "shape mismatch" ]
;;

let%test_unit "static tuple patterns bind all dimensions used in the shape contract" =
  let%fox reshape
    ~dims:((rows, cols) : (int * int[@static]))
    (x : (Value.t[@shape [ rows * cols ]]))
    : (Value.t[@shape [ rows; cols ]])
    =
    Value.reshape x ~dims:[: rows; cols :]
  in
  let run = Fox.jit (reshape ~dims:(2, 3)) in
  expect_value
    (run (vector [ 1.; 2.; 3.; 4.; 5.; 6. ]))
    (matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ]);
  expect_error (fun () -> run (vector [ 1.; 2. ])) [ "path x"; "shape mismatch" ]
;;

module Named = struct
  let%fox affine ~(scale : Value.t) (x : Value.t) ~bias:(b : Value.t) : Value.t =
    Value.O.((scale * x) + b)
  ;;
end

let%test_unit "labels survive currying, aliases, reordered calls, JIT and gradients" =
  let scale, x, bias = Value.of_float 2., Value.of_float 3., Value.of_float 4. in
  let args = ~scale, x, ~bias in
  let fn = Named.affine in
  let%fox use (x : Value.t) : Value.t =
    let partial = (fn [@fox]) ~bias in
    let fn x = partial x ~scale in
    fn x
  in
  let expected = Value.of_float 10. in
  expect_value (Fox.jit use x) expected;
  expect_value (eval ~f:(fun () -> (Named.affine [@fox]) ~bias ~scale x)) expected;
  expect_value (Fox.jit_uncurried fn args) expected;
  let run = Fox.jit fn in
  let shifted = run ~bias in
  expect_value (shifted x ~scale) expected;
  let tupled : ((scale:Value.t * Value.t * bias:Value.t) -> Value.t) Fox.Fn.t =
    Fox.Fn.tupled fn
  in
  expect_value (eval ~f:(fun () -> Fox.Fn.call tupled args)) expected;
  let ~scale:ds, dx, ~bias:db = Fox.jit (Fox.grad fn) ~scale x ~bias in
  expect_value ds x;
  expect_value dx scale;
  expect_value db (Value.of_float 1.)
;;

let%test_unit "val%fox preserves five mixed arguments through JIT and gradients" =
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
  let value, (~bias:dbias, ~a:da, dx, ~b:db, dy) = partial ~bias x ~a y in
  expect_value value (Value.of_float (-18.));
  expect_value (Option.value_exn dbias) (Value.of_float 1.);
  expect_value da x;
  expect_value dx a;
  expect_value db (Value.of_float (-7.));
  expect_value dy (Value.of_float (-5.));
  expect_value
    (Fox.jit_uncurried M.difference (~bias:None, ~a, x, ~b, y))
    (Value.of_float (-29.))
;;

let%test_unit "four positional arguments and a flat tuple result preserve order" =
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
  expect_value w b;
  expect_value x c;
  expect_value y d;
  expect_value z a
;;

let%test_unit "labelled tuples round trip as a single argument and as a result" =
  let%fox swap ((~left, ~right) : left:Value.t * right:Value.t)
    : right:Value.t * left:Value.t
    =
    ~right, ~left
  in
  let left, right = Value.of_float 1., Value.of_float 2. in
  let ~right:r, ~left:l = Fox.jit swap (~left, ~right) in
  expect_value l left;
  expect_value r right
;;

let%test_unit "an intermediate validates existing bindings without adding new dimensions" =
  let%fox check (x : Value.t) : Value.t =
    let named : (Value.t[@shape [ unbound ]]) = x in
    named
  in
  let x = vector [ 1.; 2. ] in
  expect_error (fun () -> Fox.Fn.call check x) [ "check"; "Unbound dimension"; "unbound" ];
  let%fox rank (x : Value.t) : Value.t =
    let scalar : (Value.t[@shape []]) = x in
    scalar
  in
  expect_error (fun () -> Fox.Fn.call rank x) [ "rank mismatch"; "path scalar" ]
;;

let%test_unit "positional partial application delays the contract check until the call" =
  let%fox dot (x : (Value.t[@shape [ n ]])) (y : (Value.t[@shape [ n ]])) : Value.t =
    Value.sum (Value.mul x y)
  in
  let with_x = (dot [@fox]) (vector [ 2.; 3. ]) in
  expect_value (eval ~f:(fun () -> with_x (vector [ 1.; 2. ]))) (Value.of_float 8.);
  expect_error (fun () -> with_x (vector [ 1. ])) [ "dot"; "path y"; "shape mismatch" ]
;;

let%test_unit "labelled AD calls preserve partial application and packed seeds" =
  let scale, x, bias = Value.of_float 2., Value.of_float 3., Value.of_float 4. in
  let seed = Value.of_float 2. in
  let tangents = ~scale:seed, seed, ~bias:seed in
  let run = Fox.jit (Fox.grad_and_value Named.affine) in
  let partial = run ~bias in
  let y, (~scale:ds, dx, ~bias:db) = partial x ~scale in
  expect_value y (Value.of_float 10.);
  expect_value ds x;
  expect_value dx scale;
  expect_value db (Value.of_float 1.);
  let ~scale:ds', dx', ~bias:db' =
    eval ~f:(fun () -> (Fox.grad Named.affine [@fox]) ~bias x ~scale)
  in
  expect_value ds' ds;
  expect_value dx' dx;
  expect_value db' db;
  let push = Fox.jit (Fox.jvp Named.affine) in
  let primal, tangent = push ~bias x ~scale ~tangents in
  expect_value primal y;
  expect_value tangent (Value.of_float 12.);
  let pull = Fox.jit (Fox.vjp Named.affine) in
  let primal, (~scale:ds, dx, ~bias:db) = pull ~scale x ~bias ~cotangents:seed in
  expect_value primal y;
  expect_value ds (Value.of_float 6.);
  expect_value dx (Value.of_float 4.);
  expect_value db seed;
  let packed = Fox.jit_uncurried (Fox.jvp Named.affine) in
  let _, tangent' = packed ((~scale, x, ~bias), tangents) in
  expect_value tangent' tangent
;;

let%test_unit "differentiate a labelled gradient with a direction" =
  let scale, x, bias = Value.of_float 2., Value.of_float 3., Value.of_float 4. in
  let tangents = ~scale, x, ~bias in
  let push = Fox.jit (Fox.jvp (Fox.grad Named.affine)) in
  let _, (~scale:ds, dx, ~bias:db) = push ~scale x ~bias ~tangents in
  expect_value ds x;
  expect_value dx scale;
  expect_value db (Value.of_float 0.)
;;

let%test_unit "an inline objective captures the batch and binds its own dimensions" =
  let%fox step (model : Model.t) (x : (Value.t[@shape [ n; m ]])) (y : Value.t)
    : Value.t * Model.t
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
  let value, grad = Fox.jit step model (matrix [ [ 1.; 0. ] ]) (vector [ 2. ]) in
  expect_value value (Value.of_float 1.);
  expect_value grad.w (vector [ 2.; 0. ]);
  expect_value grad.bias (Value.of_float 2.)
;;

let%test_unit "inline Fox functions use an explicit name or a source location" =
  let f =
    [%fox
      fun [@name "pairs"] [@requires n mod size = 0] (size : (int[@static]))
        (x : (Value.t[@shape [ n ]]))
        : Value.t ->
        Value.sum x]
  in
  let grad = Fox.grad (f 2) in
  [%test_eq: string] (Fox.Fn.signature grad).name "grad pairs";
  expect_error
    (fun () -> Fox.jit grad (vector [ 1. ]))
    [ "grad pairs"; "requirement failed" ];
  let unnamed = fun%fox (x : (Value.t[@shape []])) : Value.t -> x in
  let name = (Fox.Fn.signature unnamed).name in
  assert (String.is_substring name ~substring:"test_fn.ml:");
  expect_error (fun () -> Fox.Fn.call unnamed (vector [ 1. ])) [ name; "rank mismatch" ]
;;

let%test_unit "val%fox exposes curried calls and AD over an abstract model" =
  let module M = Signature_model in
  let w = vector [ 2.; 3. ] in
  let model = M.create w in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 1.; 2. ] in
  let model = M.t_of_tree (Fox.Spec.tree_of_t M.fox_spec model) in
  expect_value (eval ~f:(fun () -> (M.run [@fox]) model ~x)) w;
  expect_value (Fox.jit_uncurried M.run (model, ~x)) w;
  let run = Fox.jit (Fox.grad_and_value M.loss) in
  let partial = run ~x in
  let loss, (dm, ~x:dx, dy) = partial model y in
  expect_value loss (Value.of_float 2.);
  expect_value (M.weights dm) (vector [ 2.; 2. ]);
  expect_value dx (matrix [ [ 4.; 6. ]; [ 4.; 6. ] ]);
  expect_value dy (vector [ -2.; -2. ]);
  let _, tangent = Fox.jit (Fox.jvp M.run) model ~x ~tangents:(model, ~x) in
  expect_value tangent (vector [ 4.; 6. ]);
  let _, (dm, ~x:_) = Fox.jit (Fox.vjp M.run) model ~x ~cotangents:y in
  expect_value (M.weights dm) y;
  expect_error
    (fun () -> Fox.jit M.run model ~x:(matrix [ [ 1. ] ]))
    [ "features"; "path x"; "shape mismatch" ]
;;

let%test_unit "val%fox preserves statics, dimension renaming, and labelled tuple inputs" =
  let module M = Signature_model in
  let left = vector [ 1.; 2. ] in
  let right = vector [ 3. ] in
  let a, b = Fox.jit M.swap (~left, ~right) in
  expect_value a right;
  expect_value b left;
  let pairs = Fox.jit (M.chunk ~size:2) in
  expect_value (pairs left) (matrix [ [ 1.; 2. ] ]);
  expect_value (Fox.jit (M.reshape ~dims:(1, 2)) left) (pairs left);
  expect_error (fun () -> pairs right) [ "requirement failed" ];
  expect_value (Fox.jit (M.scale 2) left) (vector [ 2.; 4. ])
;;

let%test_unit "Fox JIT preserves Float32 gradients and the requested result location" =
  let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
  let input = Value.of_float32 3.0s in
  let grad = Fox.grad square in
  let device = Fox.jit grad input in
  let host = Fox.jit_uncurried ~result:`Host grad input in
  assert (Fox_jit.is_device device);
  assert (not (Fox_jit.is_device host));
  expect_value host (Value.of_float32 6.0s);
  expect_value device host
;;

let%test_unit "linear preserves zero or more leading axes across tracing and AD" =
  let linear = Signature_model.linear in
  let h = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let b = vector [ 1.; 2.; 3. ] in
  let run = Fox.jit linear ~h ~b in
  let tensor dims data =
    Tensor.of_list Float data |> Tensor.reshape ~dims |> Value.of_tensor
  in
  let x = vector [ 1.; 2. ] in
  expect_value (run x) (vector [ 10.; 14.; 18. ]);
  expect_value (run (matrix [ [ 1.; 2. ] ])) (matrix [ [ 10.; 14.; 18. ] ]);
  let inputs = [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ] in
  let outputs = [ 10.; 14.; 18.; 20.; 28.; 36.; 30.; 42.; 54.; 40.; 56.; 72. ] in
  let x = tensor [: 2; 2; 2 :] inputs in
  let expected = tensor [: 2; 2; 3 :] outputs in
  expect_value (eval ~f:(fun () -> (linear [@fox]) ~h ~b x)) expected;
  expect_value (run x) expected;
  expect_value (run (tensor [: 2; 1; 2; 2 :] inputs)) (tensor [: 2; 1; 2; 3 :] outputs);
  let tangents = ~h, ~b, Value.of_tensor (Tensor.zeros ~dims:(Value.dims x)) in
  let _, tangent = Fox.jit (Fox.jvp linear) ~h ~b x ~tangents in
  expect_value tangent expected;
  let cotangents = tensor [: 2; 2; 3 :] (List.init 12 ~f:(fun _ -> 1.)) in
  let y, (~h:dh, ~b:db, dx) = Fox.jit (Fox.vjp linear) ~h ~b x ~cotangents in
  expect_value y expected;
  expect_value dh (matrix [ [ 16.; 16.; 16. ]; [ 20.; 20.; 20. ] ]);
  expect_value db (vector [ 4.; 4.; 4. ]);
  expect_value dx (tensor [: 2; 2; 2 :] [ 6.; 15.; 6.; 15.; 6.; 15.; 6.; 15. ]);
  expect_error (fun () -> run (Value.of_float 1.)) [ "linear"; "path x"; "rank mismatch" ];
  expect_error (fun () -> run expected) [ "linear"; "path x"; "axis 2"; "shape mismatch" ]
;;

let%test_unit "prefixes are shared across inputs and checked on intermediates and outputs"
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
  let mismatch = [ "shape prefix mismatch"; "leading" ] in
  expect_error (fun () -> Fox.Fn.call same (matrix, v)) ("arg2" :: mismatch);
  expect_error (fun () -> Fox.Fn.call same (matrix, single_row)) ("arg2" :: mismatch);
  let%fox wrong (x : (Value.t[@shape leading @ [ n ]]))
    : (Value.t[@shape leading @ [ n ]])
    =
    Value.reshape x ~dims:[: 1; 2; 2 :]
  in
  expect_error (fun () -> Fox.jit wrong matrix) ("output" :: mismatch);
  let%fox intermediate (x : (Value.t[@shape leading @ [ n ]])) : Value.t =
    let flat : (Value.t[@shape leading @ [ n * 2 ]]) = Value.reshape x ~dims:[: -1 :] in
    flat
  in
  expect_error (fun () -> Fox.jit intermediate matrix) ("path flat" :: mismatch);
  let%fox unbound (x : Value.t) : (Value.t[@shape leading]) = x in
  expect_error (fun () -> Fox.Fn.call unbound v) [ "Unbound shape prefix"; "leading" ]
;;

let%test_unit "whole shapes include scalars and can bind across record fields" =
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
  expect_value (run { x = scalar; y = v }) scalar;
  expect_value (run { x = v; y = m }) v;
  expect_error (fun () -> run { x = scalar; y = m }) [ "arg1.y"; "shape prefix mismatch" ]
;;

let%test_unit "optional trees preserve nested absence without allocating dummy tensors" =
  let spec = Fox.Spec.option (Fox.Spec.option Fox.Spec.value) in
  let round_trip input ~leaves =
    let tree = Fox.Spec.tree_of_t spec input in
    let def = Value_tree.to_def tree in
    [%test_eq: int] (Value_tree.Def.length def) leaves;
    Value_tree.unflatten (Value_tree.flatten tree) ~def |> Fox.Spec.t_of_tree spec
  in
  assert (Option.is_none (round_trip None ~leaves:0));
  assert (Option.is_none (Option.value_exn (round_trip (Some None) ~leaves:0)));
  let x = Value.of_float 1. in
  let result = round_trip (Some (Some x)) ~leaves:1 in
  expect_value (Option.value_exn (Option.value_exn result)) x
;;

let%test_unit "optional statics specialize once and optional tensors vary per call" =
  let f = Signature_model.weighted_sum 2 in
  let x = vector [ 2.; 3. ] in
  let weights = vector [ 4.; 5. ] in
  let run = Fox.jit f in
  expect_value (run x) (Value.of_float 10.);
  let weighted = run ~weights in
  expect_value (weighted x) (Value.of_float 46.);
  expect_value (run ?weights:None x) (Value.of_float 10.);
  expect_value (run ~weights:x x) (Value.of_float 26.);
  expect_value (Fox.jit_uncurried f (~weights:None, x)) (run x);
  expect_value (Fox.jit_uncurried f (~weights:(Some weights), x)) (weighted x);
  let short = vector [ 3. ] in
  expect_error (fun () -> run short) [ "weighted_sum"; "requirement failed" ];
  expect_error (fun () -> run ~weights:short x) [ "weighted_sum"; "shape mismatch" ];
  let one = Fox.jit (Signature_model.weighted_sum ~size:1 2) in
  expect_value (one short) (Value.of_float 6.)
;;

let%test_unit "optional defaults run once per specialization and can be forwarded" =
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
  [%test_eq: int] !defaults 1;
  let call f = eval ~f:(fun () -> (f [@fox]) (Value.of_float 2.)) in
  expect_value (call f) (Value.of_float 3.);
  expect_value (call f) (Value.of_float 3.);
  expect_value (call (make ~enabled:false 1)) (Value.of_float 2.);
  [%test_eq: int] !defaults 1
;;

let%test_unit "optional gradient leaves and tangent seeds follow the primal tree" =
  let f = Signature_model.weighted_sum 2 in
  let x = vector [ 2.; 3. ] in
  let weights = vector [ 4.; 5. ] in
  let ones = vector [ 1.; 1. ] in
  let run = Fox.jit (Fox.grad_and_value f) in
  let y, (~weights:dw, dx) = run x in
  expect_value y (Value.of_float 10.);
  assert (Option.is_none dw);
  expect_value dx (vector [ 2.; 2. ]);
  let y, (~weights:dw, dx) = run ~weights x in
  expect_value y (Value.of_float 46.);
  expect_value (Option.value_exn dw) (vector [ 4.; 6. ]);
  expect_value dx (vector [ 8.; 10. ]);
  let ~weights:dw', dx' = eval ~f:(fun () -> (Fox.grad f [@fox]) ~weights x) in
  expect_value (Option.value_exn dw') (Option.value_exn dw);
  expect_value dx' dx;
  let push = Fox.jit (Fox.jvp f) in
  let _, dy = push x ~tangents:(~weights:None, ones) in
  expect_value dy (Value.of_float 4.);
  let _, dy = push ~weights x ~tangents:(~weights:(Some ones), ones) in
  expect_value dy (Value.of_float 28.);
  expect_error
    (fun () -> push ~weights x ~tangents:(~weights:None, ones))
    [ "primals and tangents" ];
  let pull = Fox.jit (Fox.vjp f) in
  let _, (~weights:dw, dx) = pull ~weights x ~cotangents:(Value.of_float 2.) in
  expect_value (Option.value_exn dw) (vector [ 8.; 12. ]);
  expect_value dx (vector [ 16.; 20. ])
;;
