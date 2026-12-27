open! Core
open! Fox_core
module Transfers = Fox_jit.Transfers

let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let check value expected =
  let actual = Value.to_tensor_exn value in
  let expected = Tensor.of_list Float expected in
  if not (Tensor.allclose actual expected)
  then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
;;

let reject ~substring f =
  match f () with
  | exception Invalid_argument message -> assert (String.is_substring message ~substring)
  | _ -> failwith "Expected an invalid device operation"
;;

let%test_unit "waiting for an upload does not copy the result or consume the owner" =
  let transfers = Transfers.create () in
  let host = vector [ 1.; 2. ] in
  Fox_jit.block_until_ready host;
  let input = Fox_jit.device_put ~transfers host in
  Fox_jit.block_until_ready input;
  [%test_eq: int] (Transfers.uploads transfers) 1;
  [%test_eq: int] (Transfers.downloads transfers) 0;
  check input [ 1.; 2. ];
  Fox_jit.release input;
  reject ~substring:"released" (fun () -> Fox_jit.block_until_ready input)
;;

let%test_unit "only the descriptor that wrapped a buffer can recover its payload" =
  let shape = Value.shape (vector [ 0. ]) in
  let backend () =
    Value.Private.Backend.create
      ~shape:(fun _ -> shape)
      ~download:(fun x -> Tensor.of_list Float [ !x ])
  in
  let owner = backend () in
  let buffer = ref 3. in
  let device = Value.Private.of_buffer owner buffer in
  assert (phys_equal buffer (Option.value_exn (Value.Private.buffer owner device)));
  assert (Option.is_none (Value.Private.buffer owner (vector [ 1. ])));
  reject ~substring:"incompatible device backend" (fun () ->
    Value.Private.buffer (backend ()) device);
  reject ~substring:"incompatible device backend" (fun () -> Fox_jit.device_put device);
  check device [ 3. ]
;;

let%test_unit "device downloads must match the declared dimensions and element type" =
  let shape = Value.shape (vector [ 0. ]) in
  List.iter
    [ Tensor.of_float 1.; Tensor.of_list Bool [ true ] ]
    ~f:(fun tensor ->
      let backend =
        Value.Private.Backend.create ~shape:(fun () -> shape) ~download:(fun () -> tensor)
      in
      let device = Value.Private.of_buffer backend () in
      let reject f = reject ~substring:"shape or element type mismatch" f in
      reject (fun () -> Value.to_tensor_exn device);
      reject (fun () -> Value.to_string device))
;;

let%test_unit "the existential cannot repackage a device owner with another shape" =
  let x = Fox_jit.device_put (vector [ 1.; 2. ]) in
  let (Value.T { value; type_id; shape = _; id = _ }) = x in
  reject ~substring:"cannot repackage" (fun () ->
    Value.create ~value ~type_id ~shape:(Value.shape (Value.of_float 0.)));
  check x [ 1.; 2. ];
  Fox_jit.release x
;;

let%test_unit "resident updates agree with host execution without any intermediate copies"
  =
  let transfers = Transfers.create () in
  let f x = Value.O.(x * x) in
  let host = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let step = Staged.unstage (Fox_jit.jit' ~transfers ~donate:List.return ~f ()) in
  let initial = vector [ 0.999999999999; 1.; -1. ] in
  let rec train x y = function
    | 0 -> x, y
    | n ->
      let y' = step y in
      reject ~substring:"donated" (fun () -> Value.to_tensor_exn y);
      reject ~substring:"donated" (fun () -> step y);
      train (host x) y' (n - 1)
  in
  let expected, actual = train initial (Fox_jit.device_put ~transfers initial) 32 in
  assert (Fox_jit.is_device actual && not (Fox_jit.is_device expected));
  [%test_eq: int] (Transfers.uploads transfers) 1;
  [%test_eq: int] (Transfers.downloads transfers) 0;
  [%test_eq: int] (Transfers.donations transfers) 32;
  assert (Tensor.allclose (Value.to_tensor_exn actual) (Value.to_tensor_exn expected));
  [%test_eq: int] (Transfers.downloads transfers) 1;
  Fox_jit.release actual;
  Fox_jit.release actual;
  reject ~substring:"released" (fun () -> Value.to_string actual)
;;

let%test_unit "mixed inputs, retained owners, captured weights and eager reads" =
  let transfers = Transfers.create () in
  let x = Fox_jit.device_put ~transfers (vector [ 1.; 2. ]) in
  let other = Fox_jit.device_put ~transfers x in
  let neg =
    Staged.unstage (Fox_jit.jit' ~transfers ~donate:List.return ~f:Value.neg ())
  in
  let y = neg x in
  [%test_eq: int] (Transfers.donations transfers) 0;
  let add =
    Staged.unstage (Fox_jit.jit' ~transfers ~result:`Host ~f:(Value.add other) ())
  in
  check (add y) [ 0.; 0. ];
  check (add (vector [ 3.; 4. ])) [ 4.; 6. ];
  [%test_eq: int] (Transfers.uploads transfers) 2;
  [%test_eq: int] (Transfers.downloads transfers) 2;
  check (eval ~f:(fun () -> Value.add other y)) [ 0.; 0. ];
  [%test_eq: int] (Transfers.downloads transfers) 4;
  ignore (Value.to_string y : string);
  [%test_eq: int] (Transfers.downloads transfers) 5;
  reject ~substring:"donated" (fun () -> eval ~f:(fun () -> Value.neg x));
  Fox_jit.release other;
  reject ~substring:"released" (fun () -> add y);
  Fox_jit.release y
;;

let%test_unit "linearize does not replay a caught read of a released device value" =
  let released = Fox_jit.device_put (Value.of_float 3.) in
  Fox_jit.release released;
  let f x =
    try Value.mul x released with
    | Invalid_argument _ -> Value.neg x
  in
  eval ~f:(fun () ->
    let y, pushforward = linearize' ~f ~primals:(Value.of_float 2.) in
    [%test_eq: float] (Value.to_float_exn y) (-2.);
    [%test_eq: float] (Value.to_float_exn (pushforward (Value.of_float 4.))) (-4.))
;;

let%test_unit "type and shape errors need no download" =
  let transfers = Transfers.create () in
  let x = Fox_jit.device_put ~transfers (vector [ 1.; 2. ]) in
  assert (Exn.does_raise (fun () -> Value.to_typed_tensor_exn Float32 x));
  assert (Exn.does_raise (fun () -> Value.to_float_exn x));
  let scalar = Fox_jit.device_put ~transfers (Value.of_float 1.) in
  let single =
    Fox_jit.device_put ~transfers (Value.of_tensor (Tensor.of_list Float32 [ 1.0s ]))
  in
  assert (Exn.does_raise (fun () -> Value.to_float32_exn scalar));
  assert (Exn.does_raise (fun () -> Value.to_float32_exn single));
  [%test_eq: int] (Transfers.downloads transfers) 0;
  List.iter [ x; scalar; single ] ~f:Fox_jit.release
;;

let%test_unit "the zero tangent of a captured device operand uploads only a scalar" =
  let transfers = Transfers.create () in
  let input = Tensor.Typed.create Float32 ~dims:[: 128 :] 2.0s |> Tensor.of_typed in
  let weights = Value.of_tensor input |> Fox_jit.device_put ~transfers in
  let f x = grad' ~x ~f:(fun x -> Value.sum (Value.mul x weights)) in
  let run = Staged.unstage (Fox_jit.jit' ~transfers ~f ()) in
  let gradient = run weights in
  (* The weights, a zero for their captured tangent and a unit cotangent. *)
  [%test_eq: int] (Transfers.uploaded_elements transfers) (Tensor.length input + 2);
  [%test_eq: int] (Transfers.downloads transfers) 0;
  assert (Tensor.allclose input (Value.to_tensor_exn gradient));
  List.iter [ weights; gradient ] ~f:Fox_jit.release
;;

let%test_unit "constant device outputs can be differentiated without an outer handler" =
  let scalar = Fox_jit.device_put (Value.of_float 1.) in
  let array = Fox_jit.device_put (vector [ 2.; 3. ]) in
  check (grad' ~x:array ~f:(fun _ -> scalar)) [ 0.; 0. ];
  let _, tangent = jvp' ~primal:scalar ~tangent:scalar ~f:(fun _ -> array) in
  check tangent [ 0.; 0. ];
  List.iter [ scalar; array ] ~f:Fox_jit.release
;;

let%test_unit "invalid calls preserve donors before execution" =
  let other = Openxla.Client.cpu () in
  let x = Fox_jit.device_put (vector [ 1.; 2. ]) in
  let y = Fox_jit.device_put ~client:other (vector [ 1.; 2. ]) in
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Value.Tuple2)
         (module Value)
         ~donate:(fun (x, _) -> [ x ])
         ~f:(fun (x, y) -> Value.add x y)
         ())
  in
  reject ~substring:"different OpenXLA client" (fun () -> run (x, y));
  reject ~substring:"different OpenXLA client" (fun () -> Fox_jit.device_put y);
  reject ~substring:"device value" (fun () -> run (vector [ 3.; 4. ], x));
  let bad = Staged.unstage (Fox_jit.jit' ~donate:(fun _ -> [ y ]) ~f:Fn.id ()) in
  reject ~substring:"only inputs" (fun () -> bad x);
  check x [ 1.; 2. ];
  check y [ 1.; 2. ];
  List.iter [ x; y ] ~f:Fox_jit.release
;;

let%test_unit "device indices stay on device, invalid outputs are discarded" =
  let transfers = Transfers.create () in
  let put = Fox_jit.device_put ~transfers in
  let ids = put (Value.indices [: 0; 2; 2 :]) in
  let bad = put (Value.indices [: 0; 3; 2 :]) in
  let table = put (vector [ 1.; 2.; 3. ]) in
  let lookup =
    Staged.unstage
      (Fox_jit.jit'
         ~result:`Device
         ~transfers
         ~f:(fun indices -> Value.gather table ~dim:0 ~indices)
         ())
  in
  reject ~substring:"index out of bounds" (fun () -> lookup bad);
  let out = lookup ids in
  [%test_eq: int] (Transfers.uploads transfers) 3;
  (* Only the two scalar check results crossed back to the host. *)
  [%test_eq: int] (Transfers.downloads transfers) 2;
  check out [ 1.; 3.; 3. ];
  List.iter [ ids; bad; table; out ] ~f:Fox_jit.release
;;

let%test_unit "donation decisions change aliases for multi-use inputs" =
  let transfers = Transfers.create () in
  let donate = ref false in
  let run =
    Staged.unstage
      (Fox_jit.jit'
         ~transfers
         ~donate:(fun x ->
           match !donate with
           | true -> [ x ]
           | false -> [])
         ~f:(fun x -> Value.O.(x + (x * x)))
         ())
  in
  let x = Fox_jit.device_put (vector [ 2.; 3. ]) in
  check (run x) [ 6.; 12. ];
  check x [ 2.; 3. ];
  [%test_eq: int] (Transfers.donations transfers) 0;
  donate := true;
  check (run x) [ 6.; 12. ];
  reject ~substring:"donated" (fun () -> Value.to_tensor_exn x);
  [%test_eq: int] (Transfers.donations transfers) 1
;;

let%test_unit "host checks precede donation, device checks run after donation" =
  let transfers = Transfers.create () in
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Value.Tuple2)
         (module Value.Tuple2)
         ~result:`Device
         ~transfers
         ~donate:(fun (x, _) -> [ x ])
         ~f:(fun (x, indices) -> Value.neg x, Value.gather x ~dim:0 ~indices)
         ())
  in
  let x = Fox_jit.device_put (vector [ 2.; 3. ]) in
  let bad = Value.indices [: 2 :] in
  reject ~substring:"out of bounds" (fun () -> run (x, bad));
  check x [ 2.; 3. ];
  [%test_eq: int] (Transfers.uploads transfers) 0;
  let ids = Fox_jit.device_put bad in
  reject ~substring:"out of bounds" (fun () -> run (x, ids));
  reject ~substring:"donated" (fun () -> Value.to_tensor_exn x);
  Fox_jit.release ids
;;

let%test_unit "host captures upload once and the trace owns its snapshot" =
  let bias = Tensor.Typed.of_list Float [ 1.; 2. ] in
  let capture = Value.of_typed_tensor bias in
  let x = Fox_jit.device_put (vector [ 3.; 4. ]) in
  let run ~retrace =
    let transfers = Transfers.create () in
    let f x = Value.add x capture in
    let call = Staged.unstage (Fox_jit.jit' ~result:`Host ~transfers ~retrace ~f ()) in
    Tensor.Typed.set bias [: 0 :] 1.;
    check (call x) [ 4.; 6. ];
    Tensor.Typed.set bias [: 0 :] 7.;
    check (call x) [ (if retrace then 10. else 4.); 6. ];
    [%test_eq: int] (Transfers.uploads transfers) (if retrace then 2 else 1)
  in
  run ~retrace:false;
  run ~retrace:true;
  Fox_jit.release x
;;

let%test_unit "cached indices are validated against the captured snapshot" =
  let ids = Tensor.Typed.of_list Int64 [ 1L ] in
  let indices = Value.of_typed_tensor ids in
  let f x = Value.gather x ~indices ~dim:0 in
  let call = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let input = vector [ 1.; 2. ] in
  check (call input) [ 2. ];
  Tensor.Typed.set ids [: 0 :] 2L;
  check (call input) [ 2. ];
  reject ~substring:"out of bounds" (fun () -> call (vector [ 1. ]));
  Tensor.Typed.set ids [: 0 :] 0L;
  check (call (vector [ 1. ])) [ 1. ]
;;
