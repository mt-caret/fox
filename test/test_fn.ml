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
  let _, tangent = Fox.jit (Fox.jvp f) (x, vector [ 1.; 1. ]) in
  expect_value tangent (Value.of_float 10.);
  let _, cotangent = Fox.jit (Fox.vjp f) (x, Value.of_float 2.) in
  expect_value cotangent (vector [ 8.; 12. ]);
  expect_error (fun () -> Fox.jit (Fox.jvp f) (x, vector [ 1. ])) [ "Fox shape mismatch" ];
  let trace = Fox.Fn.trace f ~in_tree_def:(Value.tree_def ~dims:[: 7 :]) in
  [%test_eq: int iarray list] (Value_tree.Def.flatten trace.out_tree_def) [ [::] ]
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

let%fox predict (model : Model.t) (x : (Value.t[@shape [ batch; features ]]))
  : (Value.t[@shape [ batch ]])
  =
  let y = Value.matmul x model.w in
  Value.add y (Value.broadcast model.bias ~dims:(Value.dims y))
;;

let%fox loss
  (model : Model.t)
  (x : (Value.t[@shape [ batch; features ]]))
  (y : (Value.t[@shape [ batch ]]))
  : (Value.t[@shape []])
  =
  let diff = Value.sub (Fox.Fn.call predict (model, x)) y in
  Value.sum (Value.mul diff diff)
;;

let%test_unit "record gradients, nested calls, and fresh bindings on every trace" =
  let%fox train_step (model : Model.t) (x : Value.t) (y : Value.t) : Value.t * Model.t =
    let%fox objective (params : Model.t) : Value.t = Fox.Fn.call loss (params, x, y) in
    Fox.Fn.call (Fox.grad_and_value objective) model
  in
  let run = Fox.jit train_step in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let value, grad = run (model, x, y) in
  expect_value value (Value.of_float 5.);
  expect_value grad.w (vector [ 2.; 4. ]);
  expect_value grad.bias (Value.of_float 6.);
  let value, grad = run (model, matrix [ [ 1.; 1. ]; [ 1.; 0. ] ], vector [ 4.; 1. ]) in
  expect_value value (Value.of_float 8.);
  expect_value grad.w (vector [ 8.; 4. ]);
  let value, grad = run (model, matrix [ [ 1.; 1. ] ], vector [ 3. ]) in
  expect_value value (Value.of_float 9.);
  expect_value grad.w (vector [ 6.; 6. ]);
  expect_error (fun () -> run (model, x, vector [ 3. ])) [ "loss"; "batch"; "path y" ];
  expect_error
    (fun () -> run ({ model with bias = y }, x, y))
    [ "model.bias"; "rank mismatch" ];
  expect_error
    (fun () -> run (model, matrix [ [ 1. ]; [ 2. ] ], y))
    [ "features"; "path x" ];
  let v, grad = run (model, x, y) in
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
  let dm, dx, dy = Fox.jit grad (model, x, y) in
  expect_value dm.w (vector [ 2.; 4. ]);
  expect_value dm.bias (Value.of_float 6.);
  expect_value dx (matrix [ [ 4.; 6. ]; [ 8.; 12. ] ]);
  expect_value dy (vector [ -2.; -4. ])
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

let%test_unit "optional shapes and scalar results for gradients" =
  let x, y = Value.of_float 7., Value.of_float 3. in
  let%fox fixed_x (v : Value.t) : Value.t = Fox.Fn.call multiply (x, v) in
  expect_value (eval ~f:(fun () -> Fox.Fn.call (Fox.grad fixed_x) y)) x;
  let v = vector [ 1.; 2. ] in
  expect_error (fun () -> Fox.jit (Fox.grad multiply) (v, v)) [ "float scalar" ]
;;

let%fox affine (x : Value.t) (params : Value.t * Value.t) : Value.t =
  let scale, bias = params in
  Value.O.((x * scale) + bias)
;;

let%test_unit "a local objective can differentiate two inputs and capture a third" =
  let%fox gradients (x : Value.t) (params : Value.t * Value.t) : Value.t * Value.t =
    let scale, bias = params in
    let%fox objective (x : Value.t) (bias : Value.t) : Value.t =
      Fox.Fn.call affine (x, (scale, bias))
    in
    Fox.Fn.call (Fox.grad objective) (x, bias)
  in
  let run = Fox.jit gradients in
  List.iter [ 3.; 5. ] ~f:(fun scale ->
    let dx, dbias = run (Value.of_float 2., (Value.of_float scale, Value.of_float 1.)) in
    expect_value dx (Value.of_float scale);
    expect_value dbias (Value.of_float 1.))
;;

let%test_unit "a local Fox function can capture a changing value" =
  let scale = ref (Value.of_float 3.) in
  let%fox scaled (x : Value.t) : Value.t = Value.mul x !scale in
  let run = Fox.jit (Fox.grad_and_value scaled) in
  let check expected =
    let y, dx = run (Value.of_float 2.) in
    expect_value y (Value.of_float expected);
    expect_value dx !scale
  in
  check 6.;
  scale := Value.of_float 5.;
  check 10.
;;

let%test_unit "a nested Fox function can capture an outer differentiation input" =
  let%fox dot (weights : (Value.t[@shape [ n ]])) (x : (Value.t[@shape [ n ]]))
    : (Value.t[@shape []])
    =
    let%fox weighted (v : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
      Value.mul weights v
    in
    Value.sum (Fox.Fn.call weighted x)
  in
  let run = Fox.jit (Fox.grad dot) in
  let weights = vector [ 2.; 3. ] in
  let x = vector [ 4.; 5. ] in
  let dw, dx = run (weights, x) in
  expect_value dw x;
  expect_value dx weights;
  expect_error
    (fun () -> run (weights, vector [ 1. ]))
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
