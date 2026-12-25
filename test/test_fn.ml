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
  let y, g = Fox.jit (Fox.grad_and_value ~wrt:Fox.Wrt.all f) x in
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
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let run = loss |> Fox.grad_and_value ~wrt:[%wrt? model, _, _] |> Fox.jit in
  let value, grad = run (model, x, y) in
  expect_value value (Value.of_float 5.);
  expect_value grad.w (vector [ 2.; 4. ]);
  expect_value grad.bias (Value.of_float 6.);
  let value, _ = run (model, matrix [ [ 1.; 1. ] ], vector [ 3. ]) in
  expect_value value (Value.of_float 9.);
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

let%test_unit "non-adjacent selections retain their input names and shape contracts" =
  let grad = Fox.grad ~wrt:[%wrt? params, _, targets] loss in
  let params, targets = Fox.Spec.unpair (Fox.Fn.output grad) in
  (match Fox.Spec.schema params, Fox.Spec.schema targets with
   | Named ("model", Node _), Named ("y", Tensor (Some [ Var "batch" ])) -> ()
   | _ -> failwith "lost selected specs");
  let run = Fox.jit grad in
  let model : Model.t = { w = vector [ 2.; 3. ]; bias = Value.of_float 1. } in
  let x = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let y = vector [ 2.; 2. ] in
  let dm, dy = run (model, x, y) in
  expect_value dm.w (vector [ 2.; 4. ]);
  expect_value dm.bias (Value.of_float 6.);
  expect_value dy (vector [ -2.; -4. ]);
  let dm, dy = run (model, matrix [ [ 1.; 1. ] ], vector [ 3. ]) in
  expect_value dm.w (vector [ 6.; 6. ]);
  expect_value dy (vector [ -6. ])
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

let%test_unit "optional shapes, scalar gradients and typed argument selection" =
  let x, y = Value.of_float 7., Value.of_float 3. in
  let dx = Fox.jit (Fox.grad ~wrt:[%wrt? x, _] multiply) in
  let dy = Fox.grad ~wrt:[%wrt? _, y] multiply in
  expect_value (dx (x, y)) y;
  expect_value (eval ~f:(fun () -> Fox.Fn.call dy (x, y))) x;
  let v = vector [ 1.; 2. ] in
  expect_error (fun () -> dx (v, v)) [ "float scalar" ]
;;

let%fox affine (x : Value.t) (params : Value.t * Value.t) : Value.t =
  let scale, bias = params in
  Value.O.((x * scale) + bias)
;;

let%test_unit "a wildcard in a nested pair still supplies a runtime input" =
  let wrt = [%wrt? x, (_, bias)] in
  let run = Fox.jit (Fox.grad ~wrt affine) in
  List.iter [ 3.; 5. ] ~f:(fun scale ->
    let dx, dbias = run (Value.of_float 2., (Value.of_float scale, Value.of_float 1.)) in
    expect_value dx (Value.of_float scale);
    expect_value dbias (Value.of_float 1.))
;;

let%test_unit "a local Fox function can capture a changing value" =
  let scale = ref (Value.of_float 3.) in
  let%fox scaled (x : Value.t) : Value.t = Value.mul x !scale in
  let run = Fox.jit (Fox.grad_and_value ~wrt:Fox.Wrt.all scaled) in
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
  let run = Fox.jit (Fox.grad ~wrt:[%wrt? weights, _] dot) in
  let weights = vector [ 2.; 3. ] in
  let x = vector [ 4.; 5. ] in
  expect_value (run (weights, x)) x;
  expect_error
    (fun () -> run (weights, vector [ 1. ]))
    [ "dot"; "path x"; "shape mismatch" ]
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
