open! Core
open! Expect_test_helpers_core
open! Fox_core
module Transfers = Fox_jit.Transfers

let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let check value expected =
  let actual = Value.to_tensor_exn value in
  let expected = Tensor.of_list Float expected in
  if not (Tensor.allclose actual expected)
  then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
;;

let show value = print_s [%sexp (Value.to_tensor_exn value : Tensor.t)]

let%expect_test "waiting for an upload does not copy the result or consume the owner" =
  let transfers = Transfers.create () in
  let host = vector [ 1.; 2. ] in
  Fox_jit.block_until_ready host;
  let input = Fox_jit.device_put ~transfers host in
  Fox_jit.block_until_ready input;
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {|
    (uploads 1)
    (downloads 0)
    |}];
  show input;
  [%expect {| (1 2) |}];
  Fox_jit.release input;
  require_does_raise (fun () -> Fox_jit.block_until_ready input);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}]
;;

let%expect_test "only the descriptor that wrapped a buffer can recover its payload" =
  let shape = Value.shape (vector [ 0. ]) in
  let backend () =
    Value.Private.Backend.create
      ~shape:(fun _ -> shape)
      ~download:(fun x -> Tensor.of_list Float [ !x ])
  in
  let owner = backend () in
  let buffer = ref 3. in
  let device = Value.Private.of_buffer owner buffer in
  let same_owner =
    phys_equal buffer (Option.value_exn (Value.Private.buffer owner device))
  in
  let host = Value.Private.buffer owner (vector [ 1. ]) in
  print_s [%message (same_owner : bool) (host : float ref option)];
  [%expect {| ((same_owner true) (host ())) |}];
  require_does_raise (fun () -> Value.Private.buffer (backend ()) device);
  [%expect {| (Invalid_argument "Fox: incompatible device backend") |}];
  require_does_raise (fun () -> Fox_jit.device_put device);
  [%expect {| (Invalid_argument "Fox: incompatible device backend") |}];
  show device;
  [%expect {| (3) |}]
;;

let%expect_test "device downloads must match the declared dimensions and element type" =
  let shape = Value.shape (vector [ 0. ]) in
  List.iter
    [ Tensor.of_float 1.; Tensor.of_list Bool [ true ] ]
    ~f:(fun tensor ->
      let backend =
        Value.Private.Backend.create ~shape:(fun () -> shape) ~download:(fun () -> tensor)
      in
      let device = Value.Private.of_buffer backend () in
      require_does_raise (fun () -> Value.to_tensor_exn device);
      [%expect
        {| (Invalid_argument "Fox: downloaded tensor shape or element type mismatch") |}];
      require_does_raise (fun () -> Value.to_string device);
      [%expect
        {| (Invalid_argument "Fox: downloaded tensor shape or element type mismatch") |}])
;;

let%expect_test "the existential cannot repackage a device owner with another shape" =
  let x = Fox_jit.device_put (vector [ 1.; 2. ]) in
  let (Value.T { value; type_id; shape = _; id = _ }) = x in
  require_does_raise (fun () ->
    Value.create ~value ~type_id ~shape:(Value.shape (Value.of_float 0.)));
  [%expect {| (Invalid_argument "Fox: cannot repackage a device buffer") |}];
  show x;
  [%expect {| (1 2) |}];
  Fox_jit.release x
;;

let%expect_test "resident updates agree with host execution without any intermediate \
                 copies"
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
      require_does_raise (fun () -> Value.to_tensor_exn y);
      [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
      require_does_raise (fun () -> step y);
      [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
      train (host x) y' (n - 1)
  in
  let expected, actual = train initial (Fox_jit.device_put ~transfers initial) 32 in
  assert (Fox_jit.is_device actual && not (Fox_jit.is_device expected));
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  print_s [%message "" ~donations:(Transfers.donations transfers : int)];
  [%expect {|
    (uploads 1)
    (downloads 0)
    (donations 32)
    |}];
  assert (Tensor.allclose (Value.to_tensor_exn actual) (Value.to_tensor_exn expected));
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 1) |}];
  Fox_jit.release actual;
  Fox_jit.release actual;
  require_does_raise (fun () -> Value.to_string actual);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}]
;;

let%expect_test "mixed inputs, retained owners, captured weights and eager reads" =
  let transfers = Transfers.create () in
  let x = Fox_jit.device_put ~transfers (vector [ 1.; 2. ]) in
  let other = Fox_jit.device_put ~transfers x in
  let neg =
    Staged.unstage (Fox_jit.jit' ~transfers ~donate:List.return ~f:Value.neg ())
  in
  let y = neg x in
  print_s [%message "" ~donations:(Transfers.donations transfers : int)];
  [%expect {| (donations 0) |}];
  let add =
    Staged.unstage (Fox_jit.jit' ~transfers ~result:`Host ~f:(Value.add other) ())
  in
  show (add y);
  [%expect {| (0 0) |}];
  show (add (vector [ 3.; 4. ]));
  [%expect {| (4 6) |}];
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {|
    (uploads 2)
    (downloads 2)
    |}];
  show (eval ~f:(fun () -> Value.add other y));
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {|
    (0 0)
    (downloads 4)
    |}];
  ignore (Value.to_string y : string);
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 5) |}];
  require_does_raise (fun () -> eval ~f:(fun () -> Value.neg x));
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  Fox_jit.release other;
  require_does_raise (fun () -> add y);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}];
  Fox_jit.release y
;;

let%expect_test "linearize does not replay a caught read of a released device value" =
  let released = Fox_jit.device_put (Value.of_float 3.) in
  Fox_jit.release released;
  let f x =
    try Value.mul x released with
    | Invalid_argument _ -> Value.neg x
  in
  eval ~f:(fun () ->
    let y, pushforward = linearize' ~f ~primals:(Value.of_float 2.) in
    let tangent = pushforward (Value.of_float 4.) in
    print_s [%message (y : Value.t) (tangent : Value.t)]);
  [%expect {|
    ((y       (Tensor -2 Float))
     (tangent (Tensor -4 Float)))
    |}]
;;

let%expect_test "type and shape errors need no download" =
  let transfers = Transfers.create () in
  let x = Fox_jit.device_put ~transfers (vector [ 1.; 2. ]) in
  require_does_raise (fun () -> Value.to_typed_tensor_exn Float32 x);
  [%expect
    {|
    ("Value.to_typed_tensor_exn: type mismatch"
      (expected Float32)
      (actual   Float))
    |}];
  require_does_raise (fun () -> Value.to_float_exn x);
  [%expect {| ("Value: expected a scalar" (dims (2))) |}];
  let scalar = Fox_jit.device_put ~transfers (Value.of_float 1.) in
  let single =
    Fox_jit.device_put ~transfers (Value.of_tensor (Tensor.of_list Float32 [ 1.0s ]))
  in
  require_does_raise (fun () -> Value.to_float32_exn scalar);
  [%expect
    {|
    ("Value.to_typed_tensor_exn: type mismatch"
      (expected Float32)
      (actual   Float))
    |}];
  require_does_raise (fun () -> Value.to_float32_exn single);
  [%expect {| ("Value: expected a scalar" (dims (1))) |}];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 0) |}];
  List.iter [ x; scalar; single ] ~f:Fox_jit.release
;;

let%expect_test "zero tangents and unit cotangents are embedded in the executable" =
  let transfers = Transfers.create () in
  let input = Tensor.Typed.create Float32 ~dims:[: 128 :] 2.0s |> Tensor.of_typed in
  let weights = Value.of_tensor input |> Fox_jit.device_put ~transfers in
  let f x = grad' ~x ~f:(fun x -> Value.sum (Value.mul x weights)) in
  let run = Staged.unstage (Fox_jit.jit' ~transfers ~f ()) in
  let gradient = run weights in
  print_s [%message "" ~uploaded_elements:(Transfers.uploaded_elements transfers : int)];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {|
    (uploaded_elements 128)
    (downloads 0)
    |}];
  assert (Tensor.allclose input (Value.to_tensor_exn gradient));
  List.iter [ weights; gradient ] ~f:Fox_jit.release
;;

let%expect_test "constant device outputs can be differentiated without an outer handler" =
  let scalar = Fox_jit.device_put (Value.of_float 1.) in
  let array = Fox_jit.device_put (vector [ 2.; 3. ]) in
  show (grad' ~x:array ~f:(fun _ -> scalar));
  [%expect {| (0 0) |}];
  let _, tangent = jvp' ~primal:scalar ~tangent:scalar ~f:(fun _ -> array) in
  show tangent;
  [%expect {| (0 0) |}];
  List.iter [ scalar; array ] ~f:Fox_jit.release
;;

let%expect_test "invalid calls preserve donors before execution" =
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
  require_does_raise (fun () -> run (x, y));
  [%expect
    {| (Invalid_argument "Fox: device value belongs to a different OpenXLA client") |}];
  require_does_raise (fun () -> Fox_jit.device_put y);
  [%expect
    {| (Invalid_argument "Fox: device value belongs to a different OpenXLA client") |}];
  require_does_raise (fun () -> run (vector [ 3.; 4. ], x));
  [%expect {| (Invalid_argument "Fox: donation requires a device value") |}];
  let bad = Staged.unstage (Fox_jit.jit' ~donate:(fun _ -> [ y ]) ~f:Fn.id ()) in
  require_does_raise (fun () -> bad x);
  [%expect {| (Invalid_argument "Fox: only inputs can be donated") |}];
  show x;
  [%expect {| (1 2) |}];
  show y;
  [%expect {| (1 2) |}];
  List.iter [ x; y ] ~f:Fox_jit.release
;;

let%expect_test "device indices stay on device, invalid outputs are discarded" =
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
  require_does_raise (fun () -> lookup bad);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  let out = lookup ids in
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  (* Both device bounds checks return one scalar. *)
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  print_s
    [%message "" ~downloaded_elements:(Transfers.downloaded_elements transfers : int)];
  [%expect {|
    (uploads 3)
    (downloads 2)
    (downloaded_elements 2)
    |}];
  show out;
  [%expect {| (1 3 3) |}];
  List.iter [ ids; bad; table; out ] ~f:Fox_jit.release
;;

let%expect_test "donation decisions change aliases for multi-use inputs" =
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
  show (run x);
  show x;
  print_s [%message "" ~donations:(Transfers.donations transfers : int)];
  [%expect {|
    (6 12)
    (2 3)
    (donations 0)
    |}];
  donate := true;
  show (run x);
  [%expect {| (6 12) |}];
  require_does_raise (fun () -> Value.to_tensor_exn x);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  print_s [%message "" ~donations:(Transfers.donations transfers : int)];
  [%expect {| (donations 1) |}]
;;

let%expect_test "host checks precede donation, device checks run after donation" =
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
  require_does_raise (fun () -> run (x, bad));
  [%expect {| (Invalid_argument "index 2 out of bounds for size 2") |}];
  show x;
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  [%expect {|
    (2 3)
    (uploads 0)
    |}];
  let ids = Fox_jit.device_put bad in
  require_does_raise (fun () -> run (x, ids));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  require_does_raise (fun () -> Value.to_tensor_exn x);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  Fox_jit.release ids
;;

let%expect_test "small host captures become literals unless retracing" =
  let bias = Tensor.Typed.of_list Float [ 1.; 2. ] in
  let capture = Value.of_typed_tensor bias in
  let x = Fox_jit.device_put (vector [ 3.; 4. ]) in
  let run ~retrace =
    let transfers = Transfers.create () in
    let f x = Value.add x capture in
    let call = Staged.unstage (Fox_jit.jit' ~result:`Host ~transfers ~retrace ~f ()) in
    Tensor.Typed.set bias [: 0 :] 1.;
    let before = call x in
    Tensor.Typed.set bias [: 0 :] 7.;
    let after = call x in
    let uploads = Transfers.uploads transfers in
    print_s
      [%message (retrace : bool) (before : Value.t) (after : Value.t) (uploads : int)]
  in
  run ~retrace:false;
  [%expect
    {|
    ((retrace false)
     (before (Tensor (4 6) (dims (2)) (type_ Float)))
     (after (Tensor (4 6) (dims (2)) (type_ Float)))
     (uploads 0))
    |}];
  run ~retrace:true;
  [%expect
    {|
    ((retrace true)
     (before (Tensor (4 6) (dims (2)) (type_ Float)))
     (after (Tensor (10 6) (dims (2)) (type_ Float)))
     (uploads 2))
    |}];
  Fox_jit.release x
;;

let%expect_test "cached indices are validated against the captured snapshot" =
  let ids = Tensor.Typed.of_list Int64 [ 1L ] in
  let indices = Value.of_typed_tensor ids in
  let f x = Value.gather x ~indices ~dim:0 in
  let call = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let input = vector [ 1.; 2. ] in
  show (call input);
  [%expect {| (2) |}];
  Tensor.Typed.set ids [: 0 :] 2L;
  show (call input);
  [%expect {| (2) |}];
  require_does_raise (fun () -> call (vector [ 1. ]));
  [%expect {| (Invalid_argument "index 2 out of bounds for size 1") |}];
  Tensor.Typed.set ids [: 0 :] 0L;
  show (call (vector [ 1. ]));
  [%expect {| (1) |}]
;;

let%expect_test "donation variants share literal, uploaded and device captures" =
  let transfers = Transfers.create () in
  let small = Tensor.Typed.create Float ~dims:[: 128 :] 1. in
  let large = Tensor.Typed.create Float ~dims:[: 129 :] 2. in
  let bias = Value.of_typed_tensor small in
  let weights = Value.of_typed_tensor large in
  let device = Fox_jit.device_put (Value.of_float 3.) in
  let donate = ref false in
  let f x =
    let shift = Value.add (Value.sum weights) device in
    let y = Value.add x bias in
    Value.add y (Value.broadcast shift ~dims:(Value.dims x)), bias
  in
  let run =
    Fox_jit.jit
      (module Value)
      (module Value.Tuple2)
      ~transfers
      ~result:`Host
      ~donate:(fun x -> if !donate then [ x ] else [])
      ~f
      ()
    |> Staged.unstage
  in
  let x = Fox_jit.device_put (Value.of_tensor (Tensor.zeros ~dims:[: 128 :])) in
  let verify (y, original) =
    Tensor.Typed.iter (Value.to_typed_tensor_exn Float y) ~f:(fun v ->
      [%test_eq: float] v 262.);
    Tensor.Typed.iter (Value.to_typed_tensor_exn Float original) ~f:(fun v ->
      [%test_eq: float] v 1.)
  in
  verify (run x);
  Tensor.Typed.fill small 10.;
  Tensor.Typed.fill large 20.;
  donate := true;
  verify (run x);
  require_does_raise (fun () -> Value.to_tensor_exn x);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  print_s [%message "" ~uploaded_elements:(Transfers.uploaded_elements transfers : int)];
  print_s [%message "" ~donations:(Transfers.donations transfers : int)];
  [%expect {|
    (uploads 1)
    (uploaded_elements 129)
    (donations 1)
    |}];
  Fox_jit.release device;
  donate := false;
  require_does_raise (fun () -> run bias);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}]
;;

let%expect_test "xla_callable takes even scalar captures from the caller" =
  let expr = build_expr' ~f:(fun x -> Value.add x (Value.of_float 3.)) ~in_dims:[::] in
  let run = Staged.unstage (Fox_jit.xla_callable expr) in
  let actual = Nonempty_list.hd (run [ Tensor.of_float 2. ] [ Tensor.of_float 7. ]) in
  print_s [%sexp (actual : Tensor.t)];
  [%expect {| 9 |}]
;;

let%expect_test "a broadcast literal divisor retains division rounding" =
  let f x =
    let divisor = Value.broadcast (Value.of_float 1e-18) ~dims:(Value.dims x) in
    Value.div x divisor
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let y = run (vector [ 1e-18; 2e-18 ]) |> Value.to_tensor_exn in
  let bits = Int64.bits_of_float (Tensor.get_exn Float y [: 0 :]) in
  print_s [%message (y : Tensor.t) (bits : Int64.Hex.t)];
  [%expect {| ((y (1 2)) (bits 0x3ff0000000000000)) |}]
;;

let%expect_test "a large embedded capture and a small parameter override the size \
                 heuristic"
  =
  let weights = Tensor.Typed.create Float ~dims:[: 256 :] 2. in
  let bias = Tensor.Typed.create Float ~dims:[::] 3. in
  let weights_value = Value.of_typed_tensor weights in
  let%fox f ~(bias : (Value.t[@static] [@fox.parameter])) (x : (Value.t[@shape [ n ]]))
    : (Value.t[@shape []])
    =
    let weights : (Value.t[@shape [ n ]] [@fox.embed]) = weights_value in
    Value.add (Value.sum (Value.mul weights x)) bias
  in
  let f = f ~bias:(Value.of_typed_tensor bias) in
  let transfers = Transfers.create () in
  let run = Fox.jit ~transfers ~result:`Host f in
  let x = Tensor.Typed.create Float ~dims:[: 256 :] 1. |> Value.of_typed_tensor in
  let device = Fox_jit.device_put x in
  let show () = print_s [%sexp (run device : Value.t)] in
  show ();
  [%expect {| (Tensor 515 Float) |}];
  Tensor.Typed.fill weights 4.;
  Tensor.Typed.fill bias 9.;
  show ();
  [%expect {| (Tensor 515 Float) |}];
  print_s [%message (Transfers.uploads transfers : int)];
  print_s [%message (Transfers.uploaded_elements transfers : int)];
  [%expect
    {|
    ("Transfers.uploads transfers" 1)
    ("Transfers.uploaded_elements transfers" 1)
    |}];
  Fox_jit.release device;
  let eager = eval ~f:(fun () -> (f [@fox]) x) in
  print_s [%message (eager : Value.t)];
  [%expect {| (eager (Tensor 1033 Float)) |}]
;;

let%expect_test "embed rejects dynamic values, retracing and device captures" =
  let x = Value.of_float 2. in
  let%fox f (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let y : (Value.t[@fox.embed]) = Value.neg x in
    y
  in
  require_does_raise (fun () -> Fox.jit f x);
  [%expect
    {|
    (Invalid_argument
     "Fox: capture annotations require a concrete captured tensor")
    |}];
  let%fox add ~(bias : (Value.t[@static] [@fox.embed])) (x : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.add x bias
  in
  require_does_raise (fun () -> Fox.jit ~retrace:true (add ~bias:x) x);
  [%expect {| (Invalid_argument "Fox: cannot embed a capture with retrace") |}];
  let transfers = Transfers.create () in
  let bias = Fox_jit.device_put ~transfers x in
  require_does_raise (fun () -> Fox.jit (add ~bias) x);
  [%expect {| (Invalid_argument "Fox: cannot embed a device capture") |}];
  print_s [%message (Transfers.downloads transfers : int)];
  Fox_jit.release bias;
  [%expect {| ("Transfers.downloads transfers" 0) |}]
;;

let%expect_test "capture policies apply to aliases only within a trace" =
  let bias = Value.of_float 2. in
  let%fox f (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let a : (Value.t[@fox.embed]) = bias in
    let b : (Value.t[@fox.parameter]) = bias in
    Value.add (Value.add a b) x
  in
  require_does_raise (fun () -> Fox.jit f bias);
  [%expect {| (Invalid_argument "Fox: conflicting policies for the same capture") |}];
  let%fox g (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let a : (Value.t[@fox.parameter]) = bias in
    Value.add (Value.add a bias) x
  in
  let transfers = Transfers.create () in
  let run = Fox.jit ~transfers ~result:`Host g in
  let device = Fox_jit.device_put bias in
  print_s [%sexp (run device : Value.t)];
  print_s [%message (Transfers.uploads transfers : int)];
  Fox_jit.release device;
  [%expect {|
    (Tensor 6 Float)
    ("Transfers.uploads transfers" 1)
    |}]
;;
