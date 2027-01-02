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

let%expect_test "reuse a slice while a compiled function keeps its captured values" =
  let storage = Tensor.of_list Float [ -1.; 2.; 3.; -1. ] in
  let dst = Tensor.sub_left storage ~pos:1 ~len:2 in
  let bias = Value.of_tensor dst in
  let add = Staged.unstage (Fox_jit.jit' ~result:`Host ~f:(Value.add bias) ()) in
  let input = vector [ 1.; 1. ] in
  show (add input);
  [%expect {| (3 4) |}];
  let read values =
    let device = Fox_jit.device_put (vector values) in
    Fox_jit.blit_to_tensor device ~dst;
    Fox_jit.release device;
    print_s [%sexp (storage : Tensor.t)]
  in
  read [ 7.; 11. ];
  [%expect {| (-1 7 11 -1) |}];
  read [ 4.; 5. ];
  [%expect {| (-1 4 5 -1) |}];
  show bias;
  [%expect {| (4 5) |}];
  show (add input);
  [%expect {| (3 4) |}]
;;

let%expect_test "a direct download preserves host representations, including BF16 bits" =
  let transfers = Transfers.create () in
  let copy src =
    let dst = Tensor.zeros_of_shape (Tensor.shape src) in
    let device = Fox_jit.device_put ~transfers (Value.of_tensor src) in
    Fox_jit.blit_to_tensor device ~dst;
    Fox_jit.release device;
    dst
  in
  print_s [%sexp (copy (Tensor.of_lit Float32 1.25s) : Tensor.t)];
  [%expect {| 1.25 |}];
  print_s [%sexp (copy (Tensor.of_list Int64 [ Int64.min_value; 7L ]) : Tensor.t)];
  [%expect {| (-9223372036854775808 7) |}];
  print_s [%sexp (copy (Tensor.of_list Bool [ true; false ]) : Tensor.t)];
  [%expect {| (true false) |}];
  let bits =
    copy (Tensor.of_list Bfloat16 (List.map [ 0x8000; 0x7fc3 ] ~f:Bfloat16.of_bits_exn))
  in
  Tensor.Typed.iter (Tensor.to_typed_exn Bfloat16 bits) ~f:(fun x ->
    printf "%04x\n" (Bfloat16.to_bits x));
  [%expect {|
    8000
    7fc3
    |}];
  print_s [%sexp (copy (Tensor.zeros ~dims:[: 2; 0 :]) : Tensor.t)];
  [%expect {| ((dims (2 0))) |}];
  print_s [%sexp (transfers : Transfers.t)];
  [%expect
    {|
    ((uploads             5)
     (downloads           5)
     (uploaded_elements   7)
     (downloaded_elements 7)
     (donations           0))
    |}]
;;

let%expect_test "failed downloads leave the destination and transfer counts unchanged" =
  let transfers = Transfers.create () in
  let host = vector [ 1.; 2. ] in
  let device = Fox_jit.device_put ~transfers host in
  let reject src ~dst =
    require_does_raise (fun () -> Fox_jit.blit_to_tensor src ~dst);
    print_s [%sexp (dst : Tensor.t)]
  in
  let dst = Tensor.of_list Float [ 3.; 4. ] in
  reject host ~dst;
  [%expect
    {|
    (Invalid_argument "Fox: blit_to_tensor requires a device value")
    (3 4)
    |}];
  (* Both destinations have the right byte length. *)
  reject device ~dst:(Tensor.of_list2_exn Float [ [ 5.; 6. ] ]);
  [%expect
    {|
    (Invalid_argument "Openxla: destination shape or kind does not match buffer")
    ((5 6))
    |}];
  reject device ~dst:(Tensor.of_list Int64 [ 7L; 8L ]);
  [%expect
    {|
    (Invalid_argument "Openxla: destination shape or kind does not match buffer")
    (7 8)
    |}];
  Fox_jit.blit_to_tensor device ~dst;
  let negate =
    Staged.unstage
      (Fox_jit.jit' ~dispatch:`Async ~transfers ~donate:List.return ~f:Value.neg ())
  in
  let result = negate device in
  reject device ~dst;
  [%expect
    {|
    (Invalid_argument "Fox: device value has been donated")
    (1 2)
    |}];
  Fox_jit.blit_to_tensor result ~dst;
  Fox_jit.release result;
  reject result ~dst;
  [%expect
    {|
    (Invalid_argument "Fox: device value has been released")
    (-1 -2)
    |}];
  print_s [%sexp (transfers : Transfers.t)];
  [%expect
    {|
    ((uploads             1)
     (downloads           2)
     (uploaded_elements   2)
     (downloaded_elements 4)
     (donations           1))
    |}]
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
  let ~value:_, ~tangent = jvp' ~primal:scalar ~tangent:scalar ~f:(fun _ -> array) in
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
  (* The upload proves the valid case. Only the failed check returned a scalar. *)
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  print_s
    [%message "" ~downloaded_elements:(Transfers.downloaded_elements transfers : int)];
  [%expect {|
    (uploads 3)
    (downloads 1)
    (downloaded_elements 1)
    |}];
  show out;
  [%expect {| (1 3 3) |}];
  List.iter [ ids; bad; table; out ] ~f:Fox_jit.release
;;

let%expect_test "unchecked along-axis indices clamp within the same row" =
  let%fox lookup
    ~(indices : (Value.t[@shape [ rows; n ]]))
    (x : (Value.t[@shape [ rows; width ]]))
    : taken:(Value.t[@shape [ rows; n ]]) * added:(Value.t[@shape [ rows; width ]])
    =
    let taken = Value.take_along_axis x ~dim:1 ~indices in
    let added =
      Value.scatter_add_along_axis taken ~dim:1 ~indices ~size:(Value.dims x).:(1)
    in
    ~taken, ~added
  in
  let x =
    Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2.; 3. ]; [ 10.; 20.; 30. ] ])
  in
  let indices = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 4L ]; [ -1L; 2L ] ]) in
  let ~taken, ~added = Fox.jit ~check_indices:false ~result:`Host lookup ~indices x in
  List.iter [ taken; added ] ~f:(fun value ->
    print_s [%sexp (Value.to_tensor_exn value : Tensor.t)]);
  [%expect {|
    ((1  3)
     (10 30))
    ((1  0 3)
     (10 0 30))
    |}]
;;

let%expect_test "one update per slice clamps indices and preserves nonfinite updates" =
  let%fox scatter
    ~(indices : (Value.t[@shape [ 1; n ]]))
    (updates : (Value.t[@shape [ 1; n ]]))
    : (Value.t[@shape [ 3; n ]])
    =
    Value.scatter_add_along_axis updates ~dim:0 ~indices ~size:3
  in
  let row type_ xs = Value.of_tensor (Tensor.of_list2_exn type_ [ xs ]) in
  let indices = row Int64 [ Int64.min_value; 1L; Int64.max_value ] in
  let updates = row Float [ Float.neg_infinity; Float.nan; 3. ] in
  require_does_raise (fun () -> Fox.jit scatter ~indices updates);
  [%expect {| (Invalid_argument "index -9223372036854775808 out of bounds for size 3") |}];
  show (Fox.jit ~check_indices:false ~result:`Host scatter ~indices updates);
  [%expect {|
    ((-INF 0   0)
     (0    NAN 0)
     (0    0   3))
    |}];
  let indices = row Int64 [ 2L; 0L; 1L ] in
  show (Fox.jit ~result:`Host scatter ~indices updates);
  [%expect {|
    ((0    NAN 0)
     (0    0   3)
     (-INF 0   0))
    |}]
;;

let%expect_test "retained uploads preserve the original indices and their bounds" =
  let transfers = Transfers.create () in
  let ids = Tensor.Typed.of_list Int64 [ 0L; 1L ] in
  let original = Fox_jit.device_put ~transfers (Value.of_typed_tensor ids) in
  let retained = Fox_jit.device_put ~transfers original in
  Fox_jit.release original;
  Tensor.Typed.fill ids Int64.min_value;
  let%fox lookup (table : (Value.t[@shape [ rows ]])) : (Value.t[@shape [ 2 ]]) =
    Value.gather table ~dim:0 ~indices:retained
  in
  let run = Fox.jit ~transfers lookup in
  let table = vector [ 4.; 5. ] in
  let output = run table in
  print_s [%message "" ~uploads:(Transfers.uploads transfers : int)];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {|
    (uploads 2)
    (downloads 0)
    |}];
  show output;
  [%expect {| (4 5) |}];
  require_does_raise (fun () -> run (vector [ 4. ]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  List.iter [ retained; output ] ~f:Fox_jit.release;
  require_does_raise (fun () -> run table);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}]
;;

let%expect_test "packed uploads prove only the bounds that hold for every slice" =
  let transfers = Transfers.create () in
  let%fox lookup (packed : (Value.t[@shape [ 1; 4 ]])) : (Value.t[@shape [ 2 ]]) =
    let read table start =
      let indices =
        Value.slice packed ~dim:1 ~start ~stop:(start + 2) |> Value.reshape ~dims:[: 2 :]
      in
      Value.gather (vector table) ~dim:0 ~indices
    in
    Value.add (read [ 1.; 2.; 3. ] 0) (read [ 10.; 20. ] 1)
  in
  let run = Fox.jit ~transfers lookup in
  let put row =
    Tensor.of_list2_exn Int64 [ row ] |> Value.of_tensor |> Fox_jit.device_put
  in
  let valid row expected ~checks =
    let packed = put row in
    let before = Transfers.downloaded_elements transfers in
    let output = run packed in
    [%test_eq: int] (Transfers.downloaded_elements transfers - before) checks;
    check output expected;
    List.iter [ packed; output ] ~f:Fox_jit.release
  in
  valid [ 1L; 0L; 1L; 0L ] [ 12.; 21. ] ~checks:0;
  valid [ 2L; 0L; 1L; 0L ] [ 13.; 21. ] ~checks:1;
  valid [ 2L; 0L; 1L; -1L ] [ 13.; 21. ] ~checks:1;
  List.iter [ -1L; 2L; Int64.min_value; Int64.max_value ] ~f:(fun bad ->
    let packed = put [ 0L; 0L; bad; 0L ] in
    require_does_raise (fun () -> run packed);
    [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
    Fox_jit.release packed);
  valid [ 0L; 1L; 0L; 0L ] [ 21.; 12. ] ~checks:0
;;

let%expect_test "partial index proofs share one checked executable" =
  let proved = Value.indices [: 0; 1 :] in
  (* The second entry prevents a proof, but lies outside the slice. *)
  let unproved = Value.indices [: 1; 2 :] in
  let invalid = Value.indices [: 2; 0 :] in
  let captured = ref proved in
  let%fox lookup ~(left : (Value.t[@shape [ 2 ]])) ~(right : (Value.t[@shape [ 2 ]]))
    : (Value.t[@shape [ 1 ]])
    =
    let table = vector [ 2.; 3. ] in
    let read ids =
      let indices = Value.slice ids ~dim:0 ~start:0 ~stop:1 in
      Value.gather table ~dim:0 ~indices
    in
    Value.O.(read left + read right + read !captured)
  in
  let test ~retrace =
    let transfers = Transfers.create () in
    let run = Fox.jit ~print_hlo:true ~transfers ~retrace lookup in
    let last = if retrace then 7 else 3 in
    for mask = 0 to last do
      let ids bit = if mask land bit = 0 then proved else unproved in
      captured := ids 4;
      let before = Transfers.downloaded_elements transfers in
      let result = run ~left:(ids 1) ~right:(ids 2) in
      [%test_eq: int]
        (Transfers.downloaded_elements transfers - before)
        (if mask = 0 then 0 else 1);
      check result [ Float.of_int (6 + Int.popcount mask) ];
      Fox_jit.release result
    done;
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    (* The first fallback was compiled for [left]. It must also check other views. *)
    captured := proved;
    require_does_raise (fun () -> run ~left:proved ~right:invalid);
    [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
    if retrace
    then (
      captured := invalid;
      require_does_raise (fun () -> run ~left:proved ~right:proved);
      [%expect {| (Invalid_argument "Fox: index out of bounds") |}]);
    compilations
  in
  let fixed = test ~retrace:false in
  let retraced = test ~retrace:true in
  print_s [%message (fixed : int) (retraced : int)];
  [%expect {|
    ((fixed    2)
     (retraced 2))
    |}]
;;

let%expect_test "arithmetic on proven indices is checked again within a trace" =
  let ids = Value.indices [: 0; 1 :] in
  let uploaded = Fox_jit.device_put ids in
  List.iter
    [ Value.neg; (fun ids -> Value.add ids ids) ]
    ~f:(fun transform ->
      let%fox lookup (ids : (Value.t[@shape [ 2 ]])) : (Value.t[@shape [ 2 ]]) =
        Value.gather (vector [ 2.; 3. ]) ~dim:0 ~indices:(transform ids)
      in
      let run = Fox.jit lookup in
      List.iter [ ids; uploaded ] ~f:(fun ids ->
        require_does_raise (fun () -> run ids);
        [%expect {| (Invalid_argument "Fox: index out of bounds") |}]));
  Fox_jit.release uploaded
;;

let%expect_test "computed indices do not inherit a donated buffer's bounds" =
  let transfers = Transfers.create () in
  let ids = Fox_jit.device_put (Value.indices [: 0; 1 :]) in
  let negate = Staged.unstage (Fox_jit.jit' ~f:Value.neg ~donate:List.return ()) in
  let bad = negate ids in
  let table = vector [ 2.; 3. ] in
  let run =
    Fox_jit.jit' ~transfers ~f:(fun indices -> Value.gather table ~indices ~dim:0) ()
    |> Staged.unstage
  in
  require_does_raise (fun () -> run ids);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  require_does_raise (fun () -> run bad);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  print_s
    [%message "" ~downloaded_elements:(Transfers.downloaded_elements transfers : int)];
  [%expect {| (downloaded_elements 1) |}];
  Fox_jit.release bad
;;

let%expect_test "unchecked indexing clamps host, device, captured and computed indices" =
  let transfers = Transfers.create () in
  let ids = Value.indices [: -1; 3 :] in
  let x = vector [ 2.; 4.; 8. ] in
  let%fox lookup
    (table : (Value.t[@shape [ rows ]]))
    (indices : (Value.t[@shape [ count ]]))
    : (Value.t[@shape [ count ]])
    =
    Value.gather table ~dim:0 ~indices
  in
  let run = Fox.jit ~transfers ~check_indices:false lookup in
  let device = Fox_jit.device_put ids in
  let outputs = [ run x ids; run x device ] in
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 0) |}];
  List.iter outputs ~f:(fun output ->
    check output [ 2.; 8. ];
    Fox_jit.release output);
  let%fox combined (x : (Value.t[@shape [ rows ]])) : (Value.t[@shape [ 2 ]]) =
    let gather indices = Value.gather x ~dim:0 ~indices in
    Value.add (gather ids) (gather (Value.reshape device ~dims:[: 2 :]))
  in
  let combined = Fox.jit_uncurried ~transfers ~check_indices:false combined in
  let n = Transfers.downloads transfers in
  let output = combined x in
  [%test_eq: int] (Transfers.downloads transfers) n;
  show output;
  [%expect {| (4 16) |}];
  List.iter [ output; device ] ~f:Fox_jit.release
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
  print_s
    [%message
      ""
        ~donations:(Transfers.donations transfers : int)
        ~downloaded_elements:(Transfers.downloaded_elements transfers : int)];
  [%expect {|
    ((donations           1)
     (downloaded_elements 1))
    |}];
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

let%expect_test "captured index views use the snapshot that proved their bounds" =
  let table = Fox_jit.device_put (vector [ 2.; 3. ]) in
  let test ~length ~retrace ~uploads ~checks =
    let ids = Tensor.Typed.create Int64 ~dims:[: length :] 0L in
    let indices = Value.of_typed_tensor ids in
    let%fox lookup (table : (Value.t[@shape [ 2 ]])) : (Value.t[@shape [ 2 ]]) =
      let indices =
        Value.reshape indices ~dims:[: 1; length :]
        |> Value.slice ~dim:1 ~start:0 ~stop:2
        |> Value.reshape ~dims:[: 2 :]
      in
      Value.gather table ~dim:0 ~indices
    in
    let transfers = Transfers.create () in
    let run = Fox.jit ~retrace ~transfers lookup in
    let read ~checks expected =
      let before = Transfers.downloaded_elements transfers in
      let output = run table in
      [%test_eq: int] (Transfers.downloaded_elements transfers - before) checks;
      check output expected;
      Fox_jit.release output
    in
    read ~checks [ 2.; 2. ];
    Tensor.Typed.set ids [: 0 :] 1L;
    let expected = if retrace then [ 3.; 2. ] else [ 2.; 2. ] in
    read ~checks expected;
    [%test_eq: int] (Transfers.uploads transfers) uploads;
    (* An invalid entry outside the slice prevents the proof but leaves the read valid. *)
    Tensor.Typed.set ids [: 2 :] (-1L);
    read ~checks:(if retrace then 1 else checks) expected;
    Tensor.Typed.set ids [: 0 :] 2L;
    if retrace then require_does_raise (fun () -> run table) else read ~checks expected
  in
  (* Literal embedding stops at 128 Int64 entries and range summaries at 131072. *)
  test ~length:4 ~retrace:false ~uploads:0 ~checks:0;
  test ~length:129 ~retrace:false ~uploads:1 ~checks:0;
  test ~length:131_073 ~retrace:false ~uploads:1 ~checks:1;
  test ~length:4 ~retrace:true ~uploads:2 ~checks:0;
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  test ~length:129 ~retrace:true ~uploads:2 ~checks:0;
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  Fox_jit.release table
;;

let%expect_test "pooling windows need no scalar bounds download" =
  let%fox pool (x : (Value.t[@shape [ 4 ]])) : (Value.t[@shape [ 2 ]]) =
    Value.reshape x ~dims:[: 1; 4; 1 :]
    |> Value.max_pool1d ~window:2
    |> Value.reshape ~dims:[: 2 :]
  in
  let transfers = Transfers.create () in
  let run = Fox.jit ~transfers pool in
  let first = run (vector [ 1.; 2.; 4.; 3. ]) in
  let second = run (vector [ 1.; 0.; 2.; 3. ]) in
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 0) |}];
  show first;
  [%expect {| (2 4) |}];
  show second;
  [%expect {| (1 3) |}];
  List.iter [ first; second ] ~f:Fox_jit.release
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

let%expect_test "proved sort, top-k and argmax ranges avoid scalar downloads" =
  let x = vector [ 2.; 3.; 1. ] in
  let run f =
    let transfers = Transfers.create () in
    let jit = Staged.unstage (Fox_jit.jit' ~transfers ~f ()) in
    let result = jit x in
    let downloads = Transfers.downloads transfers in
    print_s [%message (downloads : int) (result : Value.t)];
    Fox_jit.release result
  in
  run (fun x -> Value.sort x ~dim:0);
  [%expect {| ((downloads 0) (result (Tensor (1 2 3) (dims (3)) (type_ Float)))) |}];
  run (fun x ->
    grad' ~x ~f:(fun x ->
      let ~values, ~indices:_ = Value.top_k x ~k:2 in
      Value.sum values));
  [%expect {| ((downloads 0) (result (Tensor (1 1 0) (dims (3)) (type_ Float)))) |}];
  run (fun x ->
    let indices = Value.argmax x ~dim:0 ~keep_dims:true in
    Value.take_along_axis x ~dim:0 ~indices);
  [%expect {| ((downloads 0) (result (Tensor (3) (dims (1)) (type_ Float)))) |}]
;;

let%expect_test "gathered indices can inherit the range of a common source" =
  let%fox lookup ~(positions : (Value.t[@shape [ 2 ]])) (table : (Value.t[@shape [ 3 ]]))
    : (Value.t[@shape [ 4 ]])
    =
    let first =
      Value.slice table ~dim:0 ~start:0 ~stop:1 |> Value.broadcast ~dims:[: 2 :]
    in
    let selected = Value.gather table ~dim:0 ~indices:positions in
    let indices = Value.concat [ first; selected ] ~dim:0 in
    Value.gather (vector [ 10.; 20. ]) ~dim:0 ~indices
  in
  let transfers = Transfers.create () in
  let run = Fox.jit ~transfers lookup in
  let show ~table ~positions =
    let before = Transfers.downloads transfers in
    let result = run ~positions:(Value.indices positions) (Value.indices table) in
    let checks = Transfers.downloads transfers - before in
    print_s [%message (checks : int) (result : Value.t)];
    Fox_jit.release result
  in
  show ~table:[: 1; 0; 1 :] ~positions:[: 1; 0 :];
  [%expect {| ((checks 0) (result (Tensor (20 20 10 20) (dims (4)) (type_ Float)))) |}];
  (* The third row is out of range, but no selected entry reads it. *)
  show ~table:[: 1; 0; 2 :] ~positions:[: 1; 0 :];
  [%expect {| ((checks 1) (result (Tensor (20 20 10 20) (dims (4)) (type_ Float)))) |}];
  require_does_raise (fun () -> show ~table:[: 1; 0; 2 :] ~positions:[: 1; 2 :]);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  show ~table:[: 0; 1; 1 :] ~positions:[: 0; 2 :];
  [%expect {| ((checks 0) (result (Tensor (10 10 10 20) (dims (4)) (type_ Float)))) |}]
;;

let%expect_test "concatenating a second source cannot inherit the first one's range" =
  let%fox lookup ~(left : (Value.t[@shape [ 1 ]])) ~(right : (Value.t[@shape [ 1 ]]))
    : (Value.t[@shape [ 2 ]])
    =
    let indices = Value.concat [ left; right ] ~dim:0 in
    Value.gather (vector [ 10.; 20. ]) ~dim:0 ~indices
  in
  let run = Fox.jit ~result:`Host lookup in
  require_does_raise (fun () ->
    run ~left:(Value.indices [: 0 :]) ~right:(Value.indices [: 9 :]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "a smaller consumer axis still checks computed indices on cache hits" =
  let table = vector [ 10.; 20. ] in
  let check_range indices =
    let f x = Value.take_along_axis table ~dim:0 ~indices:(indices x) in
    let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
    check (run (vector [ 0.; 2.; 1. ])) [ 20. ];
    require_does_raise (fun () -> run (vector [ 0.; 1.; 2. ]));
    check (run (vector [ 2.; 1.; 0. ])) [ 10. ]
  in
  check_range (fun x ->
    let ~indices, ~values:_ = Value.top_k x ~k:1 in
    indices);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  check_range (Value.argmax ~dim:0 ~keep_dims:true);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "negative axes in raw argsort expressions are normalized" =
  let data = Tensor.of_list Float [ 3.; 1.; 2. ] in
  let input : Expr.Var.t = { name = "input"; shape = Tensor.shape data } in
  let output : Expr.Var.t =
    { name = "indices"; shape = { dims = [: 3 :]; type_ = T Int64 } }
  in
  let argsort value = Op.Argsort { value; dim = -1; descending = false } in
  let expr =
    Expr.create
      ~parameters:[ input ]
      ~consts:Expr.Var.Map.empty
      ~equations:[ { var = output; op = argsort (Expr.Atom.Var input) } ]
      ~return_vals:[ Var output ]
      ~out_tree_def:(Value_tree.Def.leaf_of_shape output.shape)
  in
  let run = Staged.unstage (Fox_jit.xla_callable expr) in
  let eager = Tensor.For_testing.eval_unchecked (argsort data) in
  let compiled = Nonempty_list.hd (run [ data ] []) in
  print_s [%message (eager : Tensor.t) (compiled : Tensor.t)];
  [%expect {|
    ((eager    (1 2 0))
     (compiled (1 2 0)))
    |}]
;;

let%expect_test "vocabulary-sized top-k uses one stable sort and preserves tied indices" =
  let%fox best (scores : (Value.t[@shape [ batch; vocab ]]))
    : values:(Value.t[@shape [ batch; 50 ]]) * indices:(Value.t[@shape [ batch; 50 ]])
    =
    Value.top_k scores ~k:50
  in
  (* The largest score occurs at 50 positions in each row. Shift those positions between
     rows to exercise the row offsets in take_along_axis as well. *)
  let scores =
    Tensor.init Float32 ~dims:[: 8; 50_257 :] ~f:(fun i ->
      Float32.of_int ((1000 * i.:(0)) + ((i.:(1) + i.:(0)) % 1000)))
    |> Value.of_tensor
  in
  let ~values, ~indices = Fox.jit ~result:`Host ~print_hlo:true best scores in
  let hlo = [%expect.output] in
  let sorts =
    String.split_lines hlo |> List.filter ~f:(String.is_substring ~substring:" sort(")
  in
  let stable = List.map sorts ~f:(String.is_substring ~substring:"is_stable=true") in
  print_s [%message (stable : bool list)];
  [%expect {| (stable (true)) |}];
  let values = Value.to_typed_tensor_exn Float32 values in
  let indices = Value.to_typed_tensor_exn Int64 indices in
  Tensor.Typed.iteri indices ~f:(fun i index ->
    let row = i.:(0) in
    let rank = i.:(1) in
    [%test_eq: int64] index (Int64.of_int (999 - row + (1000 * rank)));
    [%test_eq: Float32.t]
      (Tensor.Typed.get values i)
      (Float32.of_int ((1000 * row) + 999)))
;;

let%fox increment (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  Value.add x (Value.of_float 1.)
;;

let%expect_test "async results compose as device inputs across immediate donation" =
  let transfers = Transfers.create () in
  let put = Fox_jit.device_put ~transfers in
  let step = Fox.jit ~dispatch:`Async ~transfers ~donate:List.return increment in
  let input = put (Value.of_float 0.) in
  let pending = step input in
  require_does_raise (fun () -> Fox_jit.block_until_ready input);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  let retained = put pending in
  let result = step pending in
  require_does_raise (fun () -> Value.to_float_exn pending);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  Fox_jit.block_until_ready result;
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 0) |}];
  print_s [%message (retained : Value.t)];
  [%expect {| (retained (Tensor 1 Float)) |}];
  Fox_jit.release retained;
  let host = Fox.jit_uncurried ~dispatch:`Async ~result:`Host increment result in
  print_s [%message (host : Value.t)];
  [%expect {| (host (Tensor 3 Float)) |}];
  assert (not (Fox_jit.is_device host));
  Fox_jit.release result
;;

module Device_lifetime = struct
  type owner =
    | Live of float
    | Released
    | Donated
  [@@deriving sexp_of]

  type action =
    | Retain
    | Use
    | Donate
    | Wait
    | Read
    | Release
  [@@deriving quickcheck, sexp_of]

  type target =
    | Latest
    | Previous
    | Original
  [@@deriving quickcheck, sexp_of]

  type t = (target * action) list [@@deriving quickcheck, sexp_of]

  type observation =
    | Done
    | Scalar of float
    | Invalid of string
  [@@deriving equal, sexp_of]

  (* Owners are ordered newest first. Initially every target denotes the sole owner.
     Donation consumes only the selected owner, including when its storage is shared.
     Releasing any dead owner is a no-op. *)
  let step owners ~index action =
    let replace state =
      List.mapi owners ~f:(fun i old -> if i = index then state else old)
    in
    match List.nth_exn owners index, action with
    | Live n, Retain -> Live n :: owners, Done
    | Live n, Use -> Live (n +. 1.) :: owners, Done
    | Live n, Donate -> Live (n +. 1.) :: replace Donated, Done
    | Live n, Read -> owners, Scalar n
    | Live _, Wait | (Released | Donated), Release -> owners, Done
    | Live _, Release -> replace Released, Done
    | Released, (Retain | Use | Donate | Wait | Read) ->
      owners, Invalid "Fox: device value has been released"
    | Donated, (Retain | Use | Donate | Wait | Read) ->
      owners, Invalid "Fox: device value has been donated"
  ;;

  let%test_unit "async ownership agrees with a scalar model across retained aliases" =
    let use = Fox.jit ~dispatch:`Async increment in
    let donate = Fox.jit ~dispatch:`Async ~donate:List.return increment in
    let run steps =
      let handles = ref [ Fox_jit.device_put (Value.of_float 0.) ] in
      let push value =
        handles := value :: !handles;
        Done
      in
      let perform owners ~index action =
        let handle = List.nth_exn !handles index in
        let next, expected = step owners ~index action in
        let actual =
          try
            match action with
            | Retain -> push (Fox_jit.device_put handle)
            | Use -> push (use handle)
            | Donate -> push (donate handle)
            | Read -> Scalar (Value.to_float_exn handle)
            | Wait ->
              Fox_jit.block_until_ready handle;
              Done
            | Release ->
              Fox_jit.release handle;
              Done
          with
          | Invalid_argument reason -> Invalid reason
        in
        if not (equal_observation expected actual)
        then
          raise_s
            [%message
              "Device transition disagrees"
                (owners : owner list)
                (index : int)
                (action : action)
                (expected : observation)
                (actual : observation)];
        next
      in
      Exn.protect
        ~finally:(fun () -> List.iter !handles ~f:Fox_jit.release)
        ~f:(fun () ->
          let owners =
            List.fold steps ~init:[ Live 0. ] ~f:(fun owners (target, action) ->
              let index =
                match target with
                | Latest -> 0
                | Previous -> Int.min 1 (List.length owners - 1)
                | Original -> List.length owners - 1
              in
              perform owners ~index action)
          in
          (* Leave adjacent async calls unsynchronized until the program demands a read. *)
          List.iteri owners ~f:(fun index _ ->
            ignore (perform owners ~index Read : owner list)))
    in
    Quickcheck.test
      quickcheck_generator
      ~seed:(`Deterministic "fox-device-owners")
      ~sizes:(Sequence.cycle_list_exn [ 12; 10; 8; 6 ])
      ~trials:64
      ~shrinker:quickcheck_shrinker
      ~sexp_of:sexp_of_t
      ~f:run
  ;;
end

let%expect_test "async sliced host indices survive immediate release of a prior result" =
  let transfers = Transfers.create () in
  let%fox lookup (ids : (Value.t[@shape [ 3 ]])) : (Value.t[@shape [ 2 ]]) =
    let indices = Value.slice ids ~dim:0 ~start:1 ~stop:3 in
    Value.gather (vector [ 2.; 4. ]) ~dim:0 ~indices
  in
  let run = Fox.jit ~dispatch:`Async ~transfers lookup in
  let first = run (Value.indices [: 0; 0; 0 :]) in
  Fox_jit.release first;
  let second = run (Value.indices [: 0; 1; 0 :]) in
  Fox_jit.block_until_ready second;
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  show second;
  [%expect {|
    (downloads 0)
    (4 2)
    |}];
  Fox_jit.release second
;;

let%expect_test "async allocation errors surface at the first wait and dependent read" =
  (* Broadcasting one Float to 2^59 bytes exceeds the CPU address space. PJRT reports the
     allocation failure through the completion event. *)
  let size = 1 lsl 56 in
  let huge = Fox.Spec.tensor [ Fox.Dim.const size ] in
  let%fox expand (x : (Value.t[@shape []])) : (Value.t[@fox.spec huge]) =
    Value.broadcast x ~dims:[: size :]
  in
  let%fox head (x : (Value.t[@fox.spec huge])) : (Value.t[@shape []]) =
    Value.sum (Value.slice x ~dim:0 ~start:0 ~stop:4)
  in
  let submit = Fox.jit ~dispatch:`Async expand in
  let next = Fox.jit ~dispatch:`Async head in
  (* Depending on when the dependent call was queued, PJRT can wrap the same allocation
     failure in either RESOURCE_EXHAUSTED or INTERNAL. *)
  let sanitize = function
    | Sexp.List [ Atom message ] ->
      let message =
        String.substr_replace_all
          message
          ~pattern:"INTERNAL: Error dispatching computation: "
          ~with_:"RESOURCE_EXHAUSTED: "
      in
      Sexp.List [ Atom message ]
    | other -> other
  in
  let with_result value ~f =
    Exn.protect ~finally:(fun () -> Fox_jit.release value) ~f:(fun () -> f value)
  in
  with_result
    (submit (Value.of_float 1.))
    ~f:(fun pending ->
      with_result (next pending) ~f:(fun result ->
        require_does_raise ~sanitize (fun () -> Fox_jit.block_until_ready pending);
        [%expect
          {| ("Openxla.Error(\"RESOURCE_EXHAUSTED: Out of memory allocating 576460752303423488 bytes.\")") |}];
        require_does_raise ~sanitize (fun () -> Value.to_float_exn result);
        [%expect
          {| ("Openxla.Error(\"RESOURCE_EXHAUSTED: Out of memory allocating 576460752303423488 bytes.\")") |}]))
;;

let%expect_test "async submission never defers a device bounds error past the call" =
  let transfers = Transfers.create () in
  let indices = Fox_jit.device_put (Value.indices [: 0; 1 :]) in
  let run =
    Staged.unstage
      (Fox_jit.jit'
         ~transfers
         ~dispatch:`Async
         ~f:(fun x -> Value.gather x ~dim:0 ~indices:(Value.neg indices))
         ())
  in
  require_does_raise (fun () -> run (vector [ 1.; 2. ]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  print_s [%message "" ~downloads:(Transfers.downloads transfers : int)];
  [%expect {| (downloads 1) |}];
  Fox_jit.release indices
;;
