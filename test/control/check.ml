open! Core
open! Expect_test_helpers_core
open! Fox_core

let flag v = Value.of_tensor (Tensor.of_lit Bool v)
let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let show value = print_s [%sexp (value : Value.t)]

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
  show x;
  let x, y = call ~predicate:(flag false) bad in
  show x;
  show y;
  require_does_raise (fun () -> call ~predicate:(flag true) bad);
  let uploaded = Fox_jit.device_put ~client bad in
  let x, _ = call ~predicate:(flag false) uploaded in
  show x;
  require_does_raise (fun () -> call ~predicate:(flag true) uploaded);
  Fox_jit.release uploaded;
  require_does_raise (fun () -> call ~predicate:ids ids);
  print_s [%message "" ~traces:(!traces : int)];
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
  require_does_raise (fun () -> mismatch ~predicate:(flag false) ids)
;;

let scans client =
  let traces = ref 0 in
  let gain = Value.of_float 2. in
  let f ~carry:(sum, product) ~input:x =
    Int.incr traces;
    let next = Value.add sum x in
    ~carry:(next, Value.mul product x), ~output:(Value.mul next gain)
  in
  let scan =
    Fox_jit.scan (module Value.Tuple2) ~client ~f ~result:`Host () |> Staged.unstage
  in
  let init = Value.of_float 0., Value.of_float 1. in
  let ~carry:(sum, product), ~outputs:ys = scan ~init (vector [ 2.; 3.; 4. ]) in
  show ys;
  print_s [%message (sum : Value.t)];
  print_s [%message (product : Value.t)];
  let ~carry:_, ~outputs:ys = scan ~init (vector [ 3.; 2.; 1. ]) in
  show ys;
  print_s [%message "" ~traces:(!traces : int)];
  let ~carry:(_, product), ~outputs:ys = scan ~init (vector []) in
  print_s [%message (product : Value.t)];
  show ys;
  let mismatch =
    Fox_jit.scan
      (module Value)
      ~client
      ~f:(fun ~carry:_ ~input -> ~carry:input, ~output:input)
      ()
    |> Staged.unstage
  in
  require_does_raise (fun () -> mismatch ~init:(vector [ 1. ]) (vector [ 1. ]));
  require_does_raise (fun () -> mismatch ~init:(Value.of_float 1.) (Value.of_float 1.))
;;

let checked_scan client =
  let table = vector [ 2.; 3. ] in
  let f ~carry ~input:index =
    let x = Value.gather table ~dim:0 ~indices:index in
    ~carry:(Value.add carry x), ~output:(Value.gt x carry)
  in
  let scan = Fox_jit.scan (module Value) ~client ~f ~result:`Host () |> Staged.unstage in
  let init = Value.of_float 0. in
  require_does_raise (fun () -> scan ~init (Value.indices [: 0; 2; 1 :]));
  let ~carry:sum, ~outputs:flags = scan ~init (Value.indices [: 0; 1; 0 :]) in
  print_s [%message (sum : Value.t)];
  show flags
;;

let%fox prefix ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
  : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
  =
  let carry = Value.add carry input in
  ~carry, ~output:carry
;;

let%fox double ~(x : (Value.t[@shape dims])) : (Value.t[@shape dims]) = Value.add x x
let%fox square ~(x : (Value.t[@shape dims])) : (Value.t[@shape dims]) = Value.mul x x

let%fox learn
  ~carry:(weight : (Value.t[@shape []]))
  ~input:(target : (Value.t[@shape []]))
  : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
  =
  let%fox loss (w : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let error = Value.sub w target in
    Value.mul error error
  in
  let ~value, ~gradient = Fox.Fn.call (Fox.grad_and_value loss) weight in
  ~carry:(Value.sub weight (Value.mul (Value.of_float 0.25) gradient)), ~output:value
;;

let typed client =
  let run = Fox.scan ~client ~result:`Host prefix in
  let ~carry:last, ~outputs:ys = run ~init:(Value.of_float 0.) (vector [ 1.; 3.; 2. ]) in
  print_s [%message (last : Value.t)];
  show ys;
  require_does_raise (fun () -> run ~init:(vector [ 0. ]) (vector [ 1. ]));
  let apply = Fox.cond ~client ~result:`Host ~on_true:double ~on_false:square () in
  let evaluate b =
    apply ~predicate:(flag b) ~x:(Value.of_float 3.) |> Value.to_float_exn
  in
  print_s [%message (evaluate true : float) (evaluate false : float)];
  let train = Fox.scan ~client ~result:`Host learn in
  let ~carry:weight, ~outputs:losses =
    train ~init:(Value.of_float 0.) (vector [ 2.; 3.; 3. ])
  in
  print_s [%message (weight : Value.t)];
  show losses
;;

let captured_indices client =
  let indices = Value.indices [: 2; -1 :] in
  let%fox lookup (table : (Value.t[@shape [ 2 ]])) : (Value.t[@shape [ 2 ]]) =
    Value.gather table ~dim:0 ~indices
  in
  let%fox pass (table : (Value.t[@shape [ 2 ]])) : (Value.t[@shape [ 2 ]]) = table in
  let table = vector [ 2.; 3. ] in
  let checked = Fox.cond ~client ~result:`Host ~on_true:lookup ~on_false:pass () in
  show (checked ~predicate:(flag false) table);
  require_does_raise (fun () -> checked ~predicate:(flag true) table);
  let transfers = Fox_jit.Transfers.create () in
  let unchecked =
    Fox.cond ~client ~transfers ~check_indices:false ~on_true:lookup ~on_false:pass ()
  in
  let table = Fox_jit.device_put ~client table in
  let predicate = Fox_jit.device_put ~client (flag true) in
  let output = unchecked ~predicate table in
  print_s [%sexp (transfers : Fox_jit.Transfers.t)];
  show output;
  List.iter [ output; predicate; table ] ~f:Fox_jit.release
;;

let unchecked_scan client =
  let table = vector [ 2.; 3. ] in
  let%fox lookup ~carry:(sum : (Value.t[@shape []])) ~input:(index : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    let x = Value.gather table ~dim:0 ~indices:index in
    ~carry:(Value.add sum x), ~output:x
  in
  let transfers = Fox_jit.Transfers.create () in
  let run = Fox.scan ~client ~transfers ~check_indices:false lookup in
  let init = Fox_jit.device_put ~client (Value.of_float 0.) in
  let indices = Fox_jit.device_put ~client (Value.indices [: -1; 2; 0 :]) in
  let ~carry:sum, ~outputs:ys = run ~init indices in
  print_s [%sexp (transfers : Fox_jit.Transfers.t)];
  print_s [%message (sum : Value.t)];
  show ys;
  List.iter [ init; indices; sum; ys ] ~f:Fox_jit.release
;;

let copies client =
  let f ~carry:_ ~input = ~carry:input, ~output:input in
  let run = Fox_jit.scan (module Value) ~client ~result:`Host ~f () |> Staged.unstage in
  let ~carry:_, ~outputs:ys = run ~init:(Value.of_float 0.) (vector [ -0. ]) in
  let y = eval ~f:(fun () -> Value.reshape ys ~dims:[::]) |> Value.to_float_exn in
  print_s [%message (1. /. y : float)];
  let xs = Tensor.of_list Bfloat16 (List.map [ 1.; -2. ] ~f:Bfloat16.of_float) in
  let init = Value.of_bfloat16 (Bfloat16.of_float 0.) in
  let ~carry:last, ~outputs:ys = run ~init (Value.of_tensor xs) in
  print_s [%message (last : Value.t)];
  show ys
;;

let resident client =
  let transfers = Fox_jit.Transfers.create () in
  let init = Fox_jit.device_put ~client (vector [ 1.; 2. ]) in
  let xs =
    Tensor.of_list2_exn Float [ [ 1.; 1. ]; [ 2.; 2. ] ]
    |> Value.of_tensor
    |> Fox_jit.device_put ~client
  in
  let f ~carry ~input = ~carry:(Value.add carry input), ~output:carry in
  let scan = Fox_jit.scan (module Value) ~client ~transfers ~f () |> Staged.unstage in
  let ~carry:final, ~outputs = scan ~init xs in
  print_s [%message (Fox_jit.is_device final : bool) (Fox_jit.is_device outputs : bool)];
  print_s [%sexp (transfers : Fox_jit.Transfers.t)];
  show outputs;
  show final;
  List.iter [ final; outputs; init; xs ] ~f:Fox_jit.release
;;

let () =
  let client =
    match (Sys.get_argv ()).(1) with
    | "cpu" -> Openxla.Client.cpu ()
    | "cuda" -> Openxla.Client.gpu ()
    | _ -> invalid_arg "expected cpu or cuda"
  in
  print_endline "branches";
  branches client;
  print_endline "scans";
  scans client;
  print_endline "checked_scan";
  checked_scan client;
  print_endline "typed";
  typed client;
  print_endline "captured_indices";
  captured_indices client;
  print_endline "unchecked_scan";
  unchecked_scan client;
  print_endline "copies";
  copies client;
  print_endline "resident";
  resident client
;;
