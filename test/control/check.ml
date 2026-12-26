open! Core
open! Fox_core

let flag v = Value.of_tensor (Tensor.of_lit Bool v)
let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let equal actual expected =
  if not (Tensor.allclose (Value.to_tensor_exn actual) expected)
  then
    raise_s [%message "Control result mismatch" (expected : Tensor.t) (actual : Value.t)]
;;

let reject f =
  match f () with
  | exception Invalid_argument _ -> ()
  | _ -> failwith "Expected invalid argument"
;;

let branches client =
  let traces = ref 0 in
  let table = vector [ 2.; 3. ] in
  let on_true indices =
    Int.incr traces;
    Value.gather table ~dim:0 ~indices, indices
  in
  let on_false indices =
    Int.incr traces;
    vector [ -1.; -1. ], indices
  in
  let call =
    Fox_jit.cond
      (module Value)
      (module Value.Tuple2)
      ~client
      ~on_true
      ~on_false
      ~result:`Host
      ()
    |> Staged.unstage
  in
  let ids = Value.indices [: 1; 1 :] in
  let bad = Value.indices [: 2; -1 :] in
  let x, _ = call ~predicate:(flag true) ids in
  equal x (Tensor.of_list Float [ 3.; 3. ]);
  let x, y = call ~predicate:(flag false) bad in
  equal x (Tensor.of_list Float [ -1.; -1. ]);
  equal y (Value.to_tensor_exn bad);
  reject (fun () -> call ~predicate:(flag true) bad);
  reject (fun () -> call ~predicate:ids ids);
  [%test_eq: int] !traces 2;
  let mismatch =
    Fox_jit.cond
      (module Value)
      (module Value)
      ~client
      ~on_true:Fn.id
      ~on_false:(fun _ -> Value.of_float 0.)
      ()
    |> Staged.unstage
  in
  reject (fun () -> mismatch ~predicate:(flag false) ids)
;;

let scans client =
  let traces = ref 0 in
  let gain = Value.of_float 2. in
  let f (sum, product) x =
    Int.incr traces;
    let next = Value.add sum x in
    (next, Value.mul product x), Value.mul next gain
  in
  let scan =
    Fox_jit.scan (module Value.Tuple2) ~client ~f ~result:`Host () |> Staged.unstage
  in
  let init = Value.of_float 0., Value.of_float 1. in
  let (sum, product), ys = scan ~init (vector [ 2.; 3.; 4. ]) in
  equal ys (Tensor.of_list Float [ 4.; 10.; 18. ]);
  [%test_eq: float] (Value.to_float_exn sum) 9.;
  [%test_eq: float] (Value.to_float_exn product) 24.;
  let _, ys = scan ~init (vector [ 3.; 2.; 1. ]) in
  equal ys (Tensor.of_list Float [ 6.; 10.; 12. ]);
  [%test_eq: int] !traces 1;
  let (_, product), ys = scan ~init (vector []) in
  [%test_eq: float] (Value.to_float_exn product) 1.;
  [%test_eq: int iarray] (Value.dims ys) [: 0 :];
  let mismatch =
    Fox_jit.scan (module Value) ~client ~f:(fun _ x -> x, x) () |> Staged.unstage
  in
  reject (fun () -> mismatch ~init:(vector [ 1. ]) (vector [ 1. ]));
  reject (fun () -> mismatch ~init:(Value.of_float 1.) (Value.of_float 1.))
;;

let checked_scan client =
  let table = vector [ 2.; 3. ] in
  let f carry index =
    let x = Value.gather table ~dim:0 ~indices:index in
    Value.add carry x, Value.gt x carry
  in
  let scan = Fox_jit.scan (module Value) ~client ~f ~result:`Host () |> Staged.unstage in
  let init = Value.of_float 0. in
  reject (fun () -> scan ~init (Value.indices [: 0; 2; 1 :]));
  let sum, flags = scan ~init (Value.indices [: 0; 1; 0 :]) in
  [%test_eq: float] (Value.to_float_exn sum) 7.;
  equal flags (Tensor.of_list Bool [ true; true; false ])
;;

let%fox prefix (carry : (Value.t[@shape []])) (x : (Value.t[@shape []]))
  : (Value.t[@shape []]) * (Value.t[@shape []])
  =
  let y = Value.add carry x in
  y, y
;;

let%fox double ~(x : Value.t) : Value.t = Value.add x x
let%fox square ~(x : Value.t) : Value.t = Value.mul x x

let%fox learn (weight : (Value.t[@shape []])) (target : (Value.t[@shape []]))
  : (Value.t[@shape []]) * (Value.t[@shape []])
  =
  let%fox loss (w : Value.t) : (Value.t[@shape []]) =
    let error = Value.sub w target in
    Value.mul error error
  in
  let value, gradient = Fox.Fn.call (Fox.grad_and_value loss) weight in
  Value.sub weight (Value.mul (Value.of_float 0.25) gradient), value
;;

let typed client =
  let run = Fox.scan ~client ~result:`Host ~state:Fox.Spec.scalar prefix in
  let last, ys = run ~init:(Value.of_float 0.) (vector [ 1.; 3.; 2. ]) in
  [%test_eq: float] (Value.to_float_exn last) 6.;
  equal ys (Tensor.of_list Float [ 1.; 4.; 6. ]);
  assert (Exn.does_raise (fun () -> run ~init:(vector [ 0. ]) (vector [ 1. ])));
  let apply = Fox.cond ~client ~result:`Host ~on_true:double ~on_false:square () in
  let evaluate b =
    apply ~predicate:(flag b) ~x:(Value.of_float 3.) |> Value.to_float_exn
  in
  [%test_eq: float] (evaluate true) 6.;
  [%test_eq: float] (evaluate false) 9.;
  let train = Fox.scan ~client ~result:`Host ~state:Fox.Spec.scalar learn in
  let weight, losses = train ~init:(Value.of_float 0.) (vector [ 2.; 3.; 3. ]) in
  [%test_eq: float] (Value.to_float_exn weight) 2.5;
  equal losses (Tensor.of_list Float [ 4.; 4.; 1. ])
;;

let copies client =
  let f _ x = x, x in
  let run = Fox_jit.scan (module Value) ~client ~result:`Host ~f () |> Staged.unstage in
  let _, ys = run ~init:(Value.of_float 0.) (vector [ -0. ]) in
  let y = eval ~f:(fun () -> Value.reshape ys ~dims:[::]) |> Value.to_float_exn in
  [%test_eq: float] (1. /. y) Float.neg_infinity;
  let xs = Tensor.of_list Bfloat16 (List.map [ 1.; -2. ] ~f:Bfloat16.of_float) in
  let init = Value.of_bfloat16 (Bfloat16.of_float 0.) in
  let last, ys = run ~init (Value.of_tensor xs) in
  [%test_eq: float] (Value.to_bfloat16_exn last |> Bfloat16.to_float) (-2.);
  equal ys xs
;;

let resident client =
  let transfers = Fox_jit.Transfers.create () in
  let init = Fox_jit.device_put ~client (vector [ 1.; 2. ]) in
  let xs =
    Tensor.of_list2_exn Float [ [ 1.; 1. ]; [ 2.; 2. ] ]
    |> Value.of_tensor
    |> Fox_jit.device_put ~client
  in
  let f state x = Value.add state x, state in
  let scan = Fox_jit.scan (module Value) ~client ~transfers ~f () |> Staged.unstage in
  let final, outputs = scan ~init xs in
  assert (Fox_jit.is_device final && Fox_jit.is_device outputs);
  [%test_eq: int] (Fox_jit.Transfers.uploads transfers) 0;
  [%test_eq: int] (Fox_jit.Transfers.downloads transfers) 0;
  equal outputs (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 2.; 3. ] ]);
  equal final (Tensor.of_list Float [ 4.; 5. ]);
  List.iter [ final; outputs; init; xs ] ~f:Fox_jit.release
;;

let () =
  let client =
    match (Sys.get_argv ()).(1) with
    | "cpu" -> Openxla.Client.cpu ()
    | "cuda" -> Openxla.Client.gpu ()
    | _ -> invalid_arg "expected cpu or cuda"
  in
  branches client;
  scans client;
  checked_scan client;
  typed client;
  copies client;
  resident client
;;
