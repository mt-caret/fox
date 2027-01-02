open! Core
open! Ox
open! Expect_test_helpers_core
open! Fox_core
module Transfers = Fox_jit.Transfers

let client =
  match Sys.getenv "FOX_TEST_MULTI_GPU" with
  | Some "1" -> Openxla.Client.gpus ~devices:[: 0; 1 :] ~memory_fraction:0.2 ()
  | _ -> Openxla.Client.cpus ~count:2
;;

let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let show values = print_s [%sexp (values : Value.t iarray)]

let%fox reduce (x : (Value.t[@shape [ n ]]))
  : index:(Value.t[@shape []])
    * sum:(Value.t[@shape [ n ]])
    * mean:(Value.t[@shape [ n ]])
  =
  let open Fox.Parallel in
  ~index:(axis_index ()), ~sum:(psum x), ~mean:(pmean x)
;;

let%expect_test "each replica sees its index and the same global reductions" =
  let run = Fox.pmap ~client ~result:`Host reduce in
  let reduced = run [: vector [ 1.; 4. ]; vector [ 3.; 2. ] :] in
  Iarray.iter reduced ~f:(fun (~index, ~sum, ~mean) ->
    print_s [%message (index : Value.t) (sum : Value.t) (mean : Value.t)]);
  [%expect
    {|
    ((index (Tensor 0 Int64))
     (sum (Tensor (4 6) (dims (2)) (type_ Float)))
     (mean (Tensor (2 3) (dims (2)) (type_ Float))))
    ((index (Tensor 1 Int64))
     (sum (Tensor (4 6) (dims (2)) (type_ Float)))
     (mean (Tensor (2 3) (dims (2)) (type_ Float))))
    |}];
  let bf16 xs =
    Value.of_tensor (Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float))
  in
  Iarray.iter
    (run [: bf16 [ 1.; 4. ]; bf16 [ 3.; 2. ] :])
    ~f:(fun (~index, ~sum, ~mean) ->
      print_s [%message (index : Value.t) (sum : Value.t) (mean : Value.t)]);
  [%expect
    {|
    ((index (Tensor 0 Int64))
     (sum (Tensor (4 6) (dims (2)) (type_ Bfloat16)))
     (mean (Tensor (2 3) (dims (2)) (type_ Bfloat16))))
    ((index (Tensor 1 Int64))
     (sum (Tensor (4 6) (dims (2)) (type_ Bfloat16)))
     (mean (Tensor (2 3) (dims (2)) (type_ Bfloat16))))
    |}]
;;

let%expect_test "sum and mean exchange tangents and cotangents between replicas" =
  let%fox product (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.mul (Fox.Parallel.psum x) (Fox.Parallel.pmean x)
  in
  let pair ~primal ~direction = Value.of_float primal, Value.of_float direction in
  let inputs = [: pair ~primal:1. ~direction:2.; pair ~primal:3. ~direction:4. :] in
  let jvp = Fox.pmap ~client ~result:`Host (Fox.jvp product) in
  Iarray.iter (jvp inputs) ~f:(fun (~value, ~tangent) ->
    print_s [%message (value : Value.t) (tangent : Value.t)]);
  [%expect
    {|
    ((value   (Tensor 8  Float))
     (tangent (Tensor 24 Float)))
    ((value   (Tensor 8  Float))
     (tangent (Tensor 24 Float)))
    |}];
  let vjp = Fox.pmap ~client ~result:`Host (Fox.vjp (Fox.remat product)) in
  Iarray.iter (vjp inputs) ~f:(fun (~value, ~cotangent) ->
    print_s [%message (value : Value.t) (cotangent : Value.t)]);
  [%expect
    {|
    ((value     (Tensor 8  Float))
     (cotangent (Tensor 24 Float)))
    ((value     (Tensor 8  Float))
     (cotangent (Tensor 24 Float)))
    |}]
;;

let%fox average (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
  Fox.Parallel.pmean x
;;

let%expect_test "one trace for two replicas, fresh inputs and asynchronous feedback" =
  let transfers = Transfers.create () in
  let traces = ref 0 in
  let%fox step (state : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Int.incr traces;
    Value.add state ((average [@fox]) state)
  in
  let run =
    Fox.pmap ~client ~transfers ~print_hlo:true ~dispatch:`Async ~donate:List.return step
  in
  let inputs =
    Iarray.mapi
      [: vector [ 1. ]; vector [ 3. ] :]
      ~f:(fun device x -> Fox_jit.device_put ~client ~device ~transfers x)
  in
  let next = run inputs in
  let final = run next in
  Iarray.iter final ~f:Fox_jit.block_until_ready;
  let compilations =
    String.split_lines [%expect.output]
    |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
  in
  let uploads = Transfers.uploads transfers in
  let downloads = Transfers.downloads transfers in
  print_s
    [%message
      "" ~traces:(!traces : int) (compilations : int) (uploads : int) (downloads : int)];
  [%expect
    {|
    ((traces       1)
     (compilations 1)
     (uploads      2)
     (downloads    0))
    |}];
  require_does_raise (fun () -> Fox_jit.block_until_ready inputs.:(0));
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  require_does_raise (fun () -> Fox_jit.block_until_ready next.:(1));
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  show final;
  Iarray.iter final ~f:Fox_jit.release;
  [%expect
    {|
    ((Tensor (7) (dims (1)) (type_ Float))
     (Tensor (9) (dims (1)) (type_ Float)))
    |}]
;;

let%expect_test "placement errors on a later device do not consume earlier inputs" =
  let run = Fox.pmap ~client ~donate:List.return average in
  let first = Fox_jit.device_put ~client ~device:0 (vector [ 0. ]) in
  let second = Fox_jit.device_put ~client ~device:0 (vector [ 1. ]) in
  require_does_raise (fun () -> ignore (run [: first; second :] : Value.t iarray));
  [%expect {| (Invalid_argument "Fox: expected local device 1, got 0") |}];
  show [: first; second :];
  Fox_jit.release first;
  Fox_jit.release second;
  [%expect
    {|
    ((Tensor (0) (dims (1)) (type_ Float))
     (Tensor (1) (dims (1)) (type_ Float)))
    |}]
;;

let%expect_test "every local input must have the same tree, types and donation positions" =
  let a = vector [ 1. ] in
  let b = vector [ 2. ] in
  let run = Fox.pmap ~client average in
  require_does_raise (fun () -> ignore (run [: a :] : Value.t iarray));
  [%expect {| (Invalid_argument "Fox.pmap: expected 2 local inputs, got 1") |}];
  require_does_raise (fun () ->
    ignore (run [: a; Value.indices [: 0 :] :] : Value.t iarray));
  [%expect
    {|
    ("Fox.pmap: input trees, shapes and types must agree"
     (device 1)
     (expected (Leaf ((dims (1)) (type_ Float))))
     (actual (Leaf ((dims (1)) (type_ Int64)))))
    |}];
  let donate x = if phys_equal a x then [ x ] else [] in
  let run = Fox.pmap ~client ~donate average in
  require_does_raise (fun () -> ignore (run [: a; b :] : Value.t iarray));
  [%expect
    {|
    (Invalid_argument
     "Fox.pmap: donate the same input positions on every replica")
    |}]
;;

let%expect_test "local shards can skip the shared index check only while all are proven" =
  let transfers = Transfers.create () in
  let table = vector [ 3.; -2. ] in
  let%fox lookup (ids : (Value.t[@shape [ 2 ]])) : (Value.t[@shape [ 1 ]]) =
    let indices = Value.slice ids ~dim:0 ~start:0 ~stop:1 in
    Value.gather table ~dim:0 ~indices |> Fox.Parallel.psum
  in
  let run = Fox.pmap ~client ~transfers ~dispatch:`Async lookup in
  let ids = Tensor.Typed.I64.init_flat ~dims:[: 2 :] ~f:I64.of_int in
  let second = Fox_jit.device_put ~client ~device:1 (Value.indices [: 1; 0 :]) in
  let inputs = [: Value.of_typed_tensor ids; second :] in
  let report () =
    let downloads = Transfers.downloaded_elements transfers in
    print_s [%message (downloads : int)]
  in
  let read () =
    let result = run inputs in
    report ();
    show result;
    Iarray.iter result ~f:Fox_jit.release
  in
  read ();
  [%expect
    {|
    (downloads 0)
    ((Tensor (1) (dims (1)) (type_ Float))
     (Tensor (1) (dims (1)) (type_ Float)))
    |}];
  (* Outside the slice, invalid data needs a device check but must still succeed. *)
  Tensor.Typed.I64.set ids [: 1 :] #2L;
  read ();
  [%expect
    {|
    (downloads 3)
    ((Tensor (1) (dims (1)) (type_ Float))
     (Tensor (1) (dims (1)) (type_ Float)))
    |}];
  Tensor.Typed.I64.set ids [: 0 :] #2L;
  require_does_raise (fun () -> read ());
  report ();
  [%expect {|
    (Invalid_argument "Fox: index out of bounds")
    (downloads 6)
    |}];
  Tensor.Typed.I64.fill ids #1L;
  read ();
  [%expect
    {|
    (downloads 6)
    ((Tensor (-4) (dims (1)) (type_ Float))
     (Tensor (-4) (dims (1)) (type_ Float)))
    |}];
  Fox_jit.release second
;;

let%expect_test "one bad index fails the entire group, then a valid call recovers" =
  let table = vector [ 2.; -1. ] in
  let%fox gather (indices : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Value.gather table ~dim:0 ~indices |> Fox.Parallel.psum
  in
  let checked = Fox.pmap ~client ~result:`Host gather in
  let unchecked = Fox.pmap ~client ~result:`Host ~check_indices:false gather in
  let inputs = [: Value.indices [: 0; 1 :]; Value.indices [: -1; 0 :] :] in
  require_does_raise (fun () -> ignore (checked inputs : Value.t iarray));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  show (checked [: inputs.:(0); Value.indices [: 1; 1 :] :]);
  [%expect
    {|
    ((Tensor (1 -2) (dims (2)) (type_ Float))
     (Tensor (1 -2) (dims (2)) (type_ Float)))
    |}];
  show (unchecked inputs);
  [%expect
    {|
    ((Tensor (4 1) (dims (2)) (type_ Float))
     (Tensor (4 1) (dims (2)) (type_ Float)))
    |}]
;;

let%expect_test "copies of the same tree have independent owners and matching placement" =
  let module Pair = Treeable.Tuple2 (Value) (Value) in
  let replicas =
    Fox_jit.device_put_replicated
      (module Pair)
      ~client
      (vector [ 0. ], Value.indices [: 1 :])
  in
  let first, first_id = replicas.:(0) in
  let second, second_id = replicas.:(1) in
  Fox_jit.release first;
  Fox_jit.release first_id;
  print_s [%sexp (second : Value.t), (second_id : Value.t)];
  [%expect
    {|
    ((Tensor (0) (dims (1)) (type_ Float))
     (Tensor (1) (dims (1)) (type_ Int64)))
    |}];
  let%fox use_capture (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Value.add x second
  in
  let run = Fox.pmap ~client use_capture in
  require_does_raise (fun () ->
    ignore (run [: vector [ 0. ]; vector [ 0. ] :] : Value.t iarray));
  [%expect
    {|
    (Invalid_argument
     "Fox.pmap: pass device values as inputs instead of capturing them")
    |}];
  Fox_jit.release second;
  Fox_jit.release second_id
;;

let%expect_test "a large host capture is uploaded once per device, then reused" =
  let transfers = Transfers.create () in
  let captured = vector (List.init 256 ~f:Float.of_int) in
  let%fox add (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Value.add x (Value.sum captured)
  in
  let run = Fox.pmap ~client ~transfers ~result:`Host add in
  let call x =
    let results = run [: Value.of_float x; Value.of_float (x +. 1.) :] in
    let uploads = Transfers.uploaded_elements transfers in
    print_s [%message (results : Value.t iarray) (uploads : int)]
  in
  call 0.;
  [%expect
    {|
    ((results (
       (Tensor 32640 Float)
       (Tensor 32641 Float)))
     (uploads 514))
    |}];
  call 2.;
  [%expect
    {|
    ((results (
       (Tensor 32642 Float)
       (Tensor 32643 Float)))
     (uploads 516))
    |}]
;;

let%expect_test "a replicated SGD step agrees with training on the global batch" =
  let%fox step ~(weight : (Value.t[@shape []])) ~(targets : (Value.t[@shape [ batch ]]))
    : (Value.t[@shape []])
    =
    let%fox loss (weight : (Value.t[@shape []])) : (Value.t[@shape []]) =
      let weight = Value.broadcast weight ~dims:(Value.dims targets) in
      let error = Value.sub weight targets in
      Value.mean (Value.mul error error)
    in
    let gradient = Fox.Parallel.pmean ((Fox.grad loss [@fox]) weight) in
    Value.sub weight (Value.mul (Value.of_float 0.25) gradient)
  in
  let run = Fox.pmap ~client ~donate:(fun (~weight, ~targets:_) -> [ weight ]) step in
  let reference = Fox.jit ~result:`Host step in
  let initial = Value.of_float 0. in
  let weights = Fox_jit.device_put_replicated (module Value) ~client initial in
  let shards = [: vector [ 0.; 2. ]; vector [ 4.; 6. ] :] in
  let global = vector [ 0.; 2.; 4.; 6. ] in
  let update weights ~single =
    let replicas =
      run (Iarray.mapi weights ~f:(fun i weight -> ~weight, ~targets:shards.:(i)))
    in
    let single = reference ~weight:single ~targets:global in
    print_s [%message (single : Value.t) (replicas : Value.t iarray)];
    ~single, ~replicas
  in
  let ~single, ~replicas = update weights ~single:initial in
  [%expect
    {|
    ((single (Tensor 1.5 Float))
     (replicas (
       (Tensor 1.5 Float)
       (Tensor 1.5 Float))))
    |}];
  let ~single:_, ~replicas = update replicas ~single in
  [%expect
    {|
    ((single (Tensor 2.25 Float))
     (replicas (
       (Tensor 2.25 Float)
       (Tensor 2.25 Float))))
    |}];
  Iarray.iter replicas ~f:Fox_jit.release
;;

let%expect_test "donation selects each input handle once and leaves retained owners alive"
  =
  let%fox add ~(left : (Value.t[@shape [ n ]])) ~(right : (Value.t[@shape [ n ]]))
    : (Value.t[@shape [ n ]])
    =
    Value.add left right
  in
  let values = Fox_jit.device_put_replicated (module Value) ~client (vector [ 1.; 2. ]) in
  let retained =
    Iarray.mapi values ~f:(fun device x -> Fox_jit.device_put ~client ~device x)
  in
  let inputs = Iarray.map values ~f:(fun x -> ~left:x, ~right:x) in
  let bad =
    Fox.pmap ~client ~donate:(fun (~left, ~right:_) -> [ left; retained.:(0) ]) add
  in
  require_does_raise (fun () -> ignore (bad inputs : Value.t iarray));
  [%expect {| (Invalid_argument "Fox: only inputs can be donated") |}];
  let donate (~left, ~right) = [ right; left; left ] in
  let run = Fox.pmap ~client ~dispatch:`Async ~donate add in
  let outputs = run inputs in
  show outputs;
  [%expect
    {|
    ((Tensor (2 4) (dims (2)) (type_ Float))
     (Tensor (2 4) (dims (2)) (type_ Float)))
    |}];
  let check_donated value =
    require_does_raise (fun () -> Fox_jit.block_until_ready value);
    [%expect {| (Invalid_argument "Fox: device value has been donated") |}]
  in
  Iarray.iter values ~f:check_donated;
  show retained;
  [%expect
    {|
    ((Tensor (1 2) (dims (2)) (type_ Float))
     (Tensor (1 2) (dims (2)) (type_ Float)))
    |}];
  let result =
    run (Iarray.map2_exn outputs retained ~f:(fun left right -> ~left, ~right))
  in
  show result;
  [%expect
    {|
    ((Tensor (3 6) (dims (2)) (type_ Float))
     (Tensor (3 6) (dims (2)) (type_ Float)))
    |}];
  Iarray.iter outputs ~f:check_donated;
  Iarray.iter retained ~f:check_donated;
  Iarray.iter result ~f:Fox_jit.release
;;

let%fox gather (x : (Value.t[@shape []])) : (Value.t[@shape [ 2 ]]) =
  Fox.Parallel.all_gather x
;;

let%fox scatter (x : (Value.t[@shape [ replicas ]])) : (Value.t[@shape []]) =
  Fox.Parallel.psum_scatter x
;;

let%expect_test "build independent shards in global replica order" =
  let put = Fox_jit.device_put_sharded (module Value) ~client in
  let values = put (fun ~replica -> Value.of_float (Float.of_int (replica + 1))) in
  show (Fox.pmap ~client ~result:`Host gather values);
  [%expect
    {|
    ((Tensor (1 2) (dims (2)) (type_ Float))
     (Tensor (1 2) (dims (2)) (type_ Float)))
    |}];
  require_does_raise (fun () ->
    put (fun ~replica -> if replica = 0 then Value.of_float 0. else values.:(1)));
  [%expect {| (Invalid_argument "Fox: expected a host tensor for each shard") |}];
  Iarray.iter values ~f:Fox_jit.release
;;

let%expect_test "gather stacks in global order and scatter returns each replica's row" =
  let%fox inspect (x : (Value.t[@shape [ n ]]))
    : rows:(Value.t[@shape [ 2; n ]]) * count:(Value.t[@shape []])
    =
    let count = Fox.Parallel.axis_size () in
    ~rows:(Fox.Parallel.all_gather x), ~count:(Value.of_float (Float.of_int count))
  in
  let run = Fox.pmap ~client ~result:`Host inspect in
  Iarray.iter
    (run [: Value.indices [: 5; 6 :]; Value.indices [: 3; 2 :] :])
    ~f:(fun (~rows, ~count) -> print_s [%message (rows : Value.t) (count : Value.t)]);
  [%expect
    {|
    ((rows (
       Tensor
       ((5 6)
        (3 2))
       (dims (2 2))
       (type_ Int64)))
     (count (Tensor 2 Float)))
    ((rows (
       Tensor
       ((5 6)
        (3 2))
       (dims (2 2))
       (type_ Int64)))
     (count (Tensor 2 Float)))
    |}];
  print_s [%sexp (Fox.Parallel.axis_size () : int)];
  [%expect {| 1 |}];
  show (Fox.pmap ~client ~result:`Host scatter [: vector [ 2.; 7. ]; vector [ 4.; 9. ] :]);
  [%expect {|
    ((Tensor 6  Float)
     (Tensor 16 Float))
    |}];
  let mask x = Value.of_tensor (Tensor.of_lit Bool x) in
  show (Fox.pmap ~client ~result:`Host gather [: mask true; mask false :]);
  [%expect
    {|
    ((Tensor (true false) (dims (2)) (type_ Bool))
     (Tensor (true false) (dims (2)) (type_ Bool)))
    |}];
  require_does_raise (fun () ->
    Fox.pmap ~client scatter [: vector [ 1. ]; vector [ 2. ] :]);
  [%expect
    {| ("psum_scatter: expected one leading row per replica" (replicas 2) (dims (1))) |}]
;;

let%expect_test "all_gather and psum_scatter transpose one another under remat" =
  let x = Value.of_float 1.
  and y = Value.of_float 3. in
  let a = vector [ 2.; 7. ]
  and b = vector [ 4.; 9. ] in
  let run = Fox.pmap ~client ~result:`Host (Fox.vjp (Fox.remat gather)) in
  let print (~value, ~cotangent) =
    print_s [%message (value : Value.t) (cotangent : Value.t)]
  in
  Iarray.iter (run [: x, a; y, b :]) ~f:print;
  [%expect
    {|
    ((value (Tensor (1 3) (dims (2)) (type_ Float))) (cotangent (Tensor 6 Float)))
    ((value (Tensor (1 3) (dims (2)) (type_ Float)))
     (cotangent (Tensor 16 Float)))
    |}];
  let run = Fox.pmap ~client ~result:`Host (Fox.vjp (Fox.remat scatter)) in
  Iarray.iter (run [: a, x; b, y :]) ~f:print;
  [%expect
    {|
    ((value (Tensor 6 Float)) (cotangent (Tensor (1 3) (dims (2)) (type_ Float))))
    ((value (Tensor 16 Float))
     (cotangent (Tensor (1 3) (dims (2)) (type_ Float))))
    |}];
  let print (~value, ~tangent) =
    print_s [%message (value : Value.t) (tangent : Value.t)]
  in
  let run = Fox.pmap ~client ~result:`Host (Fox.jvp gather) in
  Iarray.iter (run [: x, y; y, x :]) ~f:print;
  [%expect
    {|
    ((value (Tensor (1 3) (dims (2)) (type_ Float)))
     (tangent (Tensor (3 1) (dims (2)) (type_ Float))))
    ((value (Tensor (1 3) (dims (2)) (type_ Float)))
     (tangent (Tensor (3 1) (dims (2)) (type_ Float))))
    |}];
  let run = Fox.pmap ~client ~result:`Host (Fox.jvp scatter) in
  Iarray.iter (run [: a, b; b, b :]) ~f:print;
  [%expect
    {|
    ((value   (Tensor 6 Float))
     (tangent (Tensor 8 Float)))
    ((value   (Tensor 16 Float))
     (tangent (Tensor 18 Float)))
    |}]
;;

let%expect_test "a replica index needs a check only when the table has too few rows" =
  let%fox row (table : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    Value.gather table ~dim:0 ~indices:(Fox.Parallel.axis_index ())
  in
  let transfers = Transfers.create () in
  let run = Fox.pmap ~client ~transfers row in
  let result = run [: vector [ 2.; 3. ]; vector [ 5.; 7. ] :] in
  print_s [%message "" ~downloads:(Transfers.downloaded_elements transfers : int)];
  [%expect {| (downloads 0) |}];
  show result;
  [%expect {|
    ((Tensor 2 Float)
     (Tensor 7 Float))
    |}];
  Iarray.iter result ~f:Fox_jit.release;
  require_does_raise (fun () -> run [: vector [ 1. ]; vector [ 2. ] :]);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "one scan exchanges a pair of sequences and returns all step outputs" =
  let%fox step
    ~(carry : (Value.t[@shape []]))
    ~(input : scale:(Value.t[@shape []]) * x:(Value.t[@shape []]))
    : carry:(Value.t[@shape []])
      * output:(total:(Value.t[@shape []]) * local_value:(Value.t[@shape []]))
    =
    let ~scale, ~x = input in
    let local_value = Value.mul scale x in
    let total = Fox.Parallel.psum local_value in
    ~carry:(Value.add carry total), ~output:(~total, ~local_value)
  in
  let run = Fox.pmap_scan ~client ~result:`Host step in
  let inputs ~init ~scale ~x =
    ~init:(Value.of_float init), ~inputs:(~scale:(vector scale), ~x:(vector x))
  in
  let show shards =
    Iarray.iter (run shards) ~f:(fun (~carry, ~outputs:(~total, ~local_value)) ->
      print_s [%message (carry : Value.t) (total : Value.t) (local_value : Value.t)])
  in
  show
    [: inputs ~init:1. ~scale:[ 2.; 3. ] ~x:[ 5.; 7. ]
     ; inputs ~init:2. ~scale:[ 1.; 1. ] ~x:[ 1.; 2. ]
    :];
  [%expect
    {|
    ((carry (Tensor 35 Float))
     (total (Tensor (11 23) (dims (2)) (type_ Float)))
     (local_value (Tensor (10 21) (dims (2)) (type_ Float))))
    ((carry (Tensor 36 Float))
     (total (Tensor (11 23) (dims (2)) (type_ Float)))
     (local_value (Tensor (1 2) (dims (2)) (type_ Float))))
    |}];
  show [: inputs ~init:7. ~scale:[] ~x:[]; inputs ~init:8. ~scale:[] ~x:[] :];
  [%expect
    {|
    ((carry (Tensor 7 Float))
     (total (Tensor ((dims (0))) (dims (0)) (type_ Float)))
     (local_value (Tensor ((dims (0))) (dims (0)) (type_ Float))))
    ((carry (Tensor 8 Float))
     (total (Tensor ((dims (0))) (dims (0)) (type_ Float)))
     (local_value (Tensor ((dims (0))) (dims (0)) (type_ Float))))
    |}];
  let uneven = inputs ~init:0. ~scale:[ 1. ] ~x:[ 0.; 1. ] in
  require_does_raise (fun () -> show [: uneven; uneven :]);
  [%expect
    {| (Invalid_argument "Fox.pmap_scan: input sequences must have the same length") |}]
;;

let%expect_test "a scan with unit outputs returns just the accumulated state" =
  let module Fold : sig
    val%fox step
      :  carry:(Value.t[@shape []])
      -> input:(Value.t[@shape []])
      -> carry:(Value.t[@shape []]) * output:unit
  end = struct
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      ~carry:(Value.add carry (Fox.Parallel.psum input)), ~output:()
    ;;
  end
  in
  let run = Fox.pmap_scan ~client ~result:`Host Fold.step in
  let shard ~init inputs = ~init:(Value.of_float init), ~inputs:(vector inputs) in
  let show shards =
    Iarray.iter (run shards) ~f:(fun (~carry, ~outputs) ->
      print_s [%message (carry : Value.t) (outputs : unit)])
  in
  show [: shard ~init:1. [ 2.; 3. ]; shard ~init:4. [ 5.; 7. ] :];
  [%expect
    {|
    ((carry (Tensor 18 Float)) (outputs ()))
    ((carry (Tensor 21 Float)) (outputs ()))
    |}];
  show [: shard ~init:1. []; shard ~init:4. [] :];
  [%expect
    {|
    ((carry (Tensor 1 Float)) (outputs ()))
    ((carry (Tensor 4 Float)) (outputs ()))
    |}]
;;

let%expect_test "one donated carry per replica, even with several updates" =
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    let next = Value.add carry (Fox.Parallel.pmean input) in
    ~carry:next, ~output:carry
  in
  let transfers = Transfers.create () in
  let run = Fox.pmap_scan ~client ~transfers ~donate:List.return ~dispatch:`Async step in
  let first = Fox_jit.device_put_replicated (module Value) ~client (Value.of_float 5.) in
  let outputs =
    Iarray.mapi first ~f:(fun i init ->
      ~init, ~inputs:(vector (if i = 0 then [ 1.; 2.; 3. ] else [ 3.; 4.; 5. ])))
    |> run
  in
  print_s
    [%message (Transfers.donations transfers : int) (Transfers.downloads transfers : int)];
  [%expect
    {|
    (("Transfers.donations transfers" 2)
     ("Transfers.downloads transfers" 0))
    |}];
  require_does_raise (fun () -> Value.to_tensor_exn first.:(0));
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  Iarray.iter outputs ~f:(fun (~carry, ~outputs) ->
    print_s [%message (carry : Value.t) (outputs : Value.t)];
    Fox_jit.release carry;
    Fox_jit.release outputs);
  [%expect
    {|
    ((carry (Tensor 14 Float))
     (outputs (Tensor (5 7 10) (dims (3)) (type_ Float))))
    ((carry (Tensor 14 Float))
     (outputs (Tensor (5 7 10) (dims (3)) (type_ Float))))
    |}]
;;

let%expect_test "a valid initial index can go out of bounds on one replica mid-loop" =
  let table = vector [ 2.; 7. ] in
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    ~carry:input, ~output:(Value.gather table ~dim:0 ~indices:carry)
  in
  let run = Fox.pmap_scan ~client ~result:`Host step in
  let shard ids =
    ~init:(Value.of_tensor (Tensor.of_lit Int64 0L)), ~inputs:(Value.indices ids)
  in
  let good = shard [: 0; 1; 1 :] in
  require_does_raise (fun () -> run [: good; shard [: 2; 0; 1 :] :]);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  Iarray.iter
    (run [: good; shard [: 1; 0; 2 :] :])
    ~f:(fun (~carry, ~outputs) ->
      print_s [%message (carry : Value.t) (outputs : Value.t)]);
  [%expect
    {|
    ((carry (Tensor 1 Int64)) (outputs (Tensor (2 2 7) (dims (3)) (type_ Float))))
    ((carry (Tensor 2 Int64)) (outputs (Tensor (2 7 2) (dims (3)) (type_ Float))))
    |}]
;;

let%expect_test "step outputs can alias either argument without hiding a swapped spec" =
  let pair = Fox.Spec.pair Fox.Spec.value Fox.Spec.value in
  let reversed = Fox.Spec.map pair ~f:Tuple2.swap ~f_inverse:Tuple2.swap in
  let check ~input ~output ~init ~f =
    let input =
      Fox.Spec.map
        input
        ~f:(fun (carry, input) -> ~carry, ~input)
        ~f_inverse:(fun (~carry, ~input) -> carry, input)
    in
    let output =
      Fox.Spec.map
        output
        ~f:(fun (carry, output) -> ~carry, ~output)
        ~f_inverse:(fun (~carry, ~output) -> carry, output)
    in
    let step = Fox.Fn.create ~name:"advance" ~input ~output f in
    let run = Fox.pmap_scan ~client ~result:`Host step in
    let shard = ~init, ~inputs:(vector [ 1.; 2.; 3. ]) in
    require_does_raise (fun () -> run [: shard; shard :])
  in
  check ~input:pair ~output:reversed ~init:(Value.of_float 5.) ~f:(fun (~carry, ~input) ->
    ~carry:(Value.add carry input), ~output:carry);
  [%expect
    {| (Invalid_argument "Fox.pmap_scan: both step specs must put the carry first") |}];
  check
    ~input:reversed
    ~output:reversed
    ~init:(vector [ 5.; 6.; 7. ])
    ~f:(fun (~carry, ~input) -> ~carry:(Value.scale carry 2.), ~output:input);
  [%expect
    {| (Invalid_argument "Fox.pmap_scan: both step specs must put the carry first") |}];
  let module Extra = struct
    include Value.Tuple2

    let tree_of_t (a, b) =
      Fox.Spec.node
        [ "fst", Value.tree_of_t a; "snd", Value.tree_of_t b; "extra", Value.tree_of_t a ]
    ;;
  end
  in
  let extra = Fox.Spec.tree (module Extra) in
  let f (~carry, ~input) = ~carry:(Value.add carry input), ~output:carry in
  check ~input:extra ~output:pair ~init:(Value.of_float 5.) ~f;
  [%expect
    {| (Invalid_argument "Fox.pmap_scan: expected exactly two fields, fst and snd") |}];
  check ~input:pair ~output:extra ~init:(Value.of_float 5.) ~f;
  [%expect
    {| (Invalid_argument "Fox.pmap_scan: expected exactly two fields, fst and snd") |}]
;;

module Group = Fox.Parallel.Group

let%expect_test "reductions and rank-ordered rows act on orthogonal mesh axes" =
  let client = Openxla.Client.cpus ~count:4 in
  let mesh = Mesh.create ~axes:[: "data", 2; "model", 2 :] ~devices:[: 2; 3; 0; 1 :] in
  let data = Mesh.axis mesh ~name:"data"
  and model = Mesh.axis mesh ~name:"model" in
  let%fox reduce (x : (Value.t[@shape []]))
    : rank:(Value.t[@shape []])
      * sum:(Value.t[@shape []])
      * mean:(Value.t[@shape []])
      * rows:(Value.t[@shape [ 2 ]])
    =
    ( ~rank:(Group.axis_index ~axis:data ())
    , ~sum:(Group.psum ~axis:data x)
    , ~mean:(Group.pmean ~axis:model x)
    , ~rows:(Group.all_gather ~axis:data x) )
  in
  let reduce = Fox.pmap ~client ~result:`Host reduce in
  let xs = [: 1.; 2.; 3.; 4. :] in
  let print (~rank, ~sum, ~mean, ~rows) =
    print_s [%message (rank : Value.t) (sum : Value.t) (mean : Value.t) (rows : Value.t)]
  in
  reduce (Iarray.map xs ~f:Value.of_float) |> Iarray.iter ~f:print;
  [%expect
    {|
    ((rank (Tensor 1   Int64))
     (sum  (Tensor 4   Float))
     (mean (Tensor 1.5 Float))
     (rows (Tensor (3 1) (dims (2)) (type_ Float))))
    ((rank (Tensor 1   Int64))
     (sum  (Tensor 6   Float))
     (mean (Tensor 1.5 Float))
     (rows (Tensor (4 2) (dims (2)) (type_ Float))))
    ((rank (Tensor 0   Int64))
     (sum  (Tensor 4   Float))
     (mean (Tensor 3.5 Float))
     (rows (Tensor (3 1) (dims (2)) (type_ Float))))
    ((rank (Tensor 0   Int64))
     (sum  (Tensor 6   Float))
     (mean (Tensor 3.5 Float))
     (rows (Tensor (4 2) (dims (2)) (type_ Float))))
    |}];
  let bf16 x = Tensor.of_lit Bfloat16 (Bfloat16.of_float x) |> Value.of_tensor in
  reduce (Iarray.map xs ~f:bf16) |> Iarray.iter ~f:print;
  [%expect
    {|
    ((rank (Tensor 1   Int64))
     (sum  (Tensor 4   Bfloat16))
     (mean (Tensor 1.5 Bfloat16))
     (rows (Tensor (3 1) (dims (2)) (type_ Bfloat16))))
    ((rank (Tensor 1   Int64))
     (sum  (Tensor 6   Bfloat16))
     (mean (Tensor 1.5 Bfloat16))
     (rows (Tensor (4 2) (dims (2)) (type_ Bfloat16))))
    ((rank (Tensor 0   Int64))
     (sum  (Tensor 4   Bfloat16))
     (mean (Tensor 3.5 Bfloat16))
     (rows (Tensor (3 1) (dims (2)) (type_ Bfloat16))))
    ((rank (Tensor 0   Int64))
     (sum  (Tensor 6   Bfloat16))
     (mean (Tensor 3.5 Bfloat16))
     (rows (Tensor (4 2) (dims (2)) (type_ Bfloat16))))
    |}];
  let%fox gather (x : (Value.t[@shape []])) : (Value.t[@shape [ 2 ]]) =
    Group.all_gather ~axis:data x
  in
  let vjp = Fox.pmap ~client ~result:`Host (Fox.vjp (Fox.remat gather)) in
  let input = Iarray.map xs ~f:(fun x -> Value.of_float x, vector [ x; 10. *. x ]) in
  vjp input |> Iarray.map ~f:(fun (~value:_, ~cotangent) -> cotangent) |> show;
  [%expect
    {|
    ((Tensor 40 Float)
     (Tensor 60 Float)
     (Tensor 4  Float)
     (Tensor 6  Float))
    |}]
;;

let reversed =
  let mesh = Mesh.create ~axes:[: "pair", 2 :] ~devices:[: 1; 0 :] in
  Mesh.axis mesh ~name:"pair"
;;

let%expect_test "rank queries depend on the replica without communicating" =
  let gather ~replay_in_remat =
    Op.Grouped { operation = All_gather { replay_in_remat }; axis = reversed; value = () }
  in
  let examples : (string * unit Op.t) list =
    [ "neg", Unary (Neg, ())
    ; "global_rank", Axis_index
    ; "rank", Group_index reversed
    ; "sum", Psum ()
    ; "gather", gather ~replay_in_remat:false
    ; "replayed", gather ~replay_in_remat:true
    ]
  in
  let names ~f =
    List.filter_map examples ~f:(fun (name, op) -> Option.some_if (f op) name)
  in
  let on_axis op = Option.equal Mesh.Axis.equal (Op.mesh_axis op) (Some reversed) in
  let saved op =
    match Op.checkpoint op ~policy:`Recompute with
    | `Save -> true
    | `Recompute | `Share_forward -> false
  in
  print_s
    [%message
      ""
        ~replica:(names ~f:Op.depends_on_replica : string list)
        ~axis:(names ~f:on_axis : string list)
        ~communication:(names ~f:Op.is_collective : string list)
        ~saved:(names ~f:saved : string list)
        ~replayed_gather:(names ~f:Op.is_replayed_gather : string list)];
  [%expect
    {|
    ((replica (global_rank rank sum gather replayed))
     (axis          (rank gather replayed))
     (communication (sum  gather replayed))
     (saved (sum gather))
     (replayed_gather (replayed)))
    |}]
;;

let%expect_test "send from global 0 to 1, reverse for the cotangent, zero unmatched rows" =
  let%fox send (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Group.ppermute ~axis:reversed ~targets:[: None; Some 0 :] x
  in
  let inputs =
    [: Value.of_float 2., Value.of_float 5.; Value.of_float 3., Value.of_float 7. :]
  in
  Fox.pmap ~client ~result:`Host (Fox.jvp send) inputs
  |> Iarray.iter ~f:(fun (~value, ~tangent) ->
    print_s [%message (value : Value.t) (tangent : Value.t)]);
  [%expect
    {|
    ((value   (Tensor 0 Float))
     (tangent (Tensor 0 Float)))
    ((value   (Tensor 2 Float))
     (tangent (Tensor 5 Float)))
    |}];
  Fox.pmap ~client ~result:`Host (Fox.vjp send) inputs
  |> Iarray.iter ~f:(fun (~value, ~cotangent) ->
    print_s [%message (value : Value.t) (cotangent : Value.t)]);
  [%expect
    {|
    ((value     (Tensor 0 Float))
     (cotangent (Tensor 7 Float)))
    ((value     (Tensor 2 Float))
     (cotangent (Tensor 0 Float)))
    |}]
;;

let%expect_test "a custom tangent can communicate on one named axis" =
  let%fox sum (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Group.psum ~axis:reversed x
  in
  let%fox tangent
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    let _ = input, primal in
    Group.psum ~axis:reversed tangent
  in
  let f = Fox.custom_jvp sum ~tangent in
  let inputs =
    [: Value.of_float 2., Value.of_float 5.; Value.of_float 3., Value.of_float 7. :]
  in
  Fox.pmap ~client ~result:`Host (Fox.vjp f) inputs
  |> Iarray.iter ~f:(fun (~value, ~cotangent) ->
    print_s [%message (value : Value.t) (cotangent : Value.t)]);
  [%expect
    {|
    ((value     (Tensor 5  Float))
     (cotangent (Tensor 12 Float)))
    ((value     (Tensor 5  Float))
     (cotangent (Tensor 12 Float)))
    |}]
;;

let%expect_test "a block exchange swaps tensor axes in its pullback" =
  let%fox exchange (x : (Value.t[@shape [ 2; 2 ]])) : (Value.t[@shape [ 4; 1 ]]) =
    Group.all_to_all ~axis:reversed ~split_axis:(-1) ~concat_axis:0 x
  in
  let inputs =
    Iarray.init 2 ~f:(fun replica ->
      let values offset ~dims =
        Tensor.of_list
          Float
          (List.init 4 ~f:(fun i -> Float.of_int ((10 * (replica + offset)) + i)))
        |> Tensor.reshape ~dims
        |> Value.of_tensor
      in
      values 0 ~dims:[: 2; 2 :], values 1 ~dims:[: 4; 1 :])
  in
  Fox.pmap ~client ~result:`Host (Fox.vjp (Fox.remat exchange)) inputs
  |> Iarray.iter ~f:(fun (~value, ~cotangent) ->
    print_s [%message (value : Value.t) (cotangent : Value.t)]);
  [%expect
    {|
    ((value (
       Tensor
       ((11)
        (13)
        (1)
        (3))
       (dims (4 1))
       (type_ Float)))
     (cotangent (
       Tensor
       ((22 12)
        (23 13))
       (dims (2 2))
       (type_ Float))))
    ((value (
       Tensor
       ((10)
        (12)
        (0)
        (2))
       (dims (4 1))
       (type_ Float)))
     (cotangent (
       Tensor
       ((20 10)
        (21 11))
       (dims (2 2))
       (type_ Float))))
    |}];
  let%fox swap (x : (Value.t[@shape [ 2; 2 ]])) : (Value.t[@shape [ 2; 2 ]]) =
    Group.all_to_all ~axis:reversed ~split_axis:1 ~concat_axis:(-1) x
  in
  Fox.pmap
    ~client
    ~result:`Host
    (Fox.jvp swap)
    (Iarray.map inputs ~f:(fun (x, _) -> x, x))
  |> Iarray.iter ~f:(fun (~value, ~tangent) ->
    print_s [%message (value : Value.t) (tangent : Value.t)]);
  [%expect
    {|
    ((value (
       Tensor
       ((11 1)
        (13 3))
       (dims (2 2))
       (type_ Float)))
     (tangent (
       Tensor
       ((11 1)
        (13 3))
       (dims (2 2))
       (type_ Float))))
    ((value (
       Tensor
       ((10 0)
        (12 2))
       (dims (2 2))
       (type_ Float)))
     (tangent (
       Tensor
       ((10 0)
        (12 2))
       (dims (2 2))
       (type_ Float))))
    |}]
;;

let%expect_test "reject mismatched groups, ambiguous sends and incomplete exchange blocks"
  =
  require_does_raise (fun () -> Group.axis_index ~axis:reversed ());
  [%expect
    {|
    ("Mesh does not match the global replica count"
     (expected 2)
     (actual   1))
    |}];
  let%fox send (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Group.ppermute ~axis:reversed ~targets:[: Some 1; Some 1 :] x
  in
  require_does_raise (fun () ->
    Fox.pmap ~client send [: Value.of_float 1.; Value.of_float 2. :]);
  [%expect {| ("ppermute: duplicate target" (target 1)) |}];
  let%fox exchange (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Group.all_to_all ~axis:reversed ~split_axis:0 ~concat_axis:0 x
  in
  require_does_raise (fun () ->
    Fox.pmap ~client exchange [: vector [ 1. ]; vector [ 2. ] :]);
  [%expect
    {|
    ("all_to_all: uneven split"
      (split_axis 0)
      (width      1)
      (size       2))
    |}]
;;

let%expect_test "different group orders with the same name have distinct staged values" =
  let forward =
    Mesh.create ~axes:[: "pair", 2 :] ~devices:[: 0; 1 :] |> Mesh.axis ~name:"pair"
  in
  let%fox gather (x : (Value.t[@shape []]))
    : forward:(Value.t[@shape [ 2 ]]) * reversed:(Value.t[@shape [ 2 ]])
    =
    ( ~forward:(Group.all_gather ~axis:forward x)
    , ~reversed:(Group.all_gather ~axis:reversed x) )
  in
  let inputs = [: Value.of_float 3.; Value.of_float 7. :] in
  Fox.pmap ~client ~result:`Host gather inputs
  |> Iarray.iter ~f:(fun (~forward, ~reversed) ->
    print_s [%message (forward : Value.t) (reversed : Value.t)]);
  [%expect
    {|
    ((forward (Tensor (3 7) (dims (2)) (type_ Float)))
     (reversed (Tensor (7 3) (dims (2)) (type_ Float))))
    ((forward (Tensor (3 7) (dims (2)) (type_ Float)))
     (reversed (Tensor (7 3) (dims (2)) (type_ Float))))
    |}]
;;

module Layout = Sharding.Tree

let%expect_test "one sharded update on a permuted 2 by 2 mesh" =
  let client = Openxla.Client.cpus ~count:4 in
  let mesh = Mesh.create ~axes:[: "data", 2; "model", 2 :] ~devices:[: 2; 3; 0; 1 :] in
  let data = Mesh.axis mesh ~name:"data"
  and model = Mesh.axis mesh ~name:"model" in
  let%fox step ~(weight : (Value.t[@shape [ n ]])) ~(target : (Value.t[@shape [ 1; n ]]))
    : weight:(Value.t[@shape [ n ]]) * loss:(Value.t[@shape []])
    =
    let%fox loss (weight : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
      let error = Value.sub weight (Value.reshape target ~dims:(Value.dims weight)) in
      Value.sum (Value.mul error error)
    in
    let ~value, ~gradient = (Fox.grad_and_value loss [@fox]) weight in
    let gradient = Group.pmean ~axis:data gradient in
    let half = Value.broadcast (Value.of_float 0.5) ~dims:(Value.dims weight) in
    ( ~weight:(Value.sub weight (Value.mul half gradient))
    , ~loss:(Group.psum ~axis:model value |> Group.pmean ~axis:data) )
  in
  let global =
    ( ~weight:(vector [ 0.; 0. ])
    , ~target:(Value.of_tensor
                 (Tensor.of_list Float [ 2.; 4.; 6.; 8. ]
                  |> Tensor.reshape ~dims:[: 2; 2 :])) )
  in
  let tensor ~dims ~axes =
    Sharding.create mesh ~global:{ Shape.dims; type_ = T Float } ~axes |> Layout.leaf
  in
  let weight = tensor ~dims:[: 2 :] ~axes:[: Some "model" :] in
  let target = tensor ~dims:[: 2; 2 :] ~axes:[: Some "data"; Some "model" :] in
  let input = Layout.pair ~fst:weight ~snd:target
  and output = Layout.pair ~fst:weight ~snd:(tensor ~dims:[::] ~axes:[::]) in
  let spec = Fox.Fn.input step in
  let inputs =
    Fox_jit.device_put_sharded (Fox.Spec.treeable spec) ~client (fun ~replica ->
      Fox.Spec.tree_of_t spec global
      |> Layout.partition input ~replica
      |> Fox.Spec.t_of_tree spec)
  in
  Iarray.iter inputs ~f:(fun (~weight, ~target) ->
    print_s [%message (weight : Value.t) (target : Value.t)]);
  [%expect
    {|
    ((weight (Tensor (0) (dims (1)) (type_ Float)))
     (target (Tensor ((6)) (dims (1 1)) (type_ Float))))
    ((weight (Tensor (0) (dims (1)) (type_ Float)))
     (target (Tensor ((8)) (dims (1 1)) (type_ Float))))
    ((weight (Tensor (0) (dims (1)) (type_ Float)))
     (target (Tensor ((2)) (dims (1 1)) (type_ Float))))
    ((weight (Tensor (0) (dims (1)) (type_ Float)))
     (target (Tensor ((4)) (dims (1 1)) (type_ Float))))
    |}];
  let run =
    Fox.shard_map
      ~client
      ~mesh
      ~input
      ~output
      ~result:`Host
      ~donate:(fun (~weight, ~target:_) -> [ weight ])
      step
  in
  let result = run inputs in
  Iarray.iter inputs ~f:(fun (~weight:_, ~target) -> Fox_jit.release target);
  Iarray.iter result ~f:(fun (~weight, ~loss) ->
    print_s [%message (weight : Value.t) (loss : Value.t)]);
  [%expect
    {|
    ((weight (Tensor (4) (dims (1)) (type_ Float))) (loss (Tensor 60 Float)))
    ((weight (Tensor (6) (dims (1)) (type_ Float))) (loss (Tensor 60 Float)))
    ((weight (Tensor (4) (dims (1)) (type_ Float))) (loss (Tensor 60 Float)))
    ((weight (Tensor (6) (dims (1)) (type_ Float))) (loss (Tensor 60 Float)))
    |}];
  let ~weight, ~target:_ = inputs.:(0) in
  require_does_raise (fun () -> Fox_jit.block_until_ready weight);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}]
;;

let%expect_test "validate the output layout before donation" =
  let mesh = Mesh.create ~axes:[: "data", 2 :] ~devices:[: 0; 1 :] in
  let layout mesh ~split =
    Sharding.create
      mesh
      ~global:{ Shape.dims = [: 2 :]; type_ = T Float }
      ~axes:[: split :]
    |> Layout.leaf
  in
  let%fox double (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Value.add x x
  in
  let input = layout mesh ~split:(Some "data") in
  let inputs = Fox_jit.device_put_replicated (module Value) ~client (vector [ 5. ]) in
  let run ~output =
    Fox.shard_map ~client ~mesh ~input ~output ~donate:(fun x -> [ x ]) double inputs
  in
  require_does_raise (fun () -> run ~output:(layout mesh ~split:None));
  [%expect
    {|
    ("Sharding: unexpected tensor tree"
      (expected (Leaf ((dims (2)) (type_ Float))))
      (actual (Leaf ((dims (1)) (type_ Float)))))
    |}];
  let other = Mesh.create ~axes:[: "data", 2 :] ~devices:[: 1; 0 :] in
  require_does_raise (fun () -> run ~output:(layout other ~split:(Some "data")));
  [%expect {| ("Sharding: leaf belongs to a different mesh" (path ())) |}];
  let%fox ordered (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Group.psum ~axis:(Mesh.axis other ~name:"data") x
  in
  require_does_raise (fun () ->
    Fox.shard_map ~client ~mesh ~input ~output:input ordered inputs);
  [%expect {| ("Fox.shard_map: collective uses another mesh" (name data)) |}];
  let%fox scanned (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
      =
      ~carry, ~output:(Group.psum ~axis:(Mesh.axis other ~name:"data") input)
    in
    let ~carry:_, ~outputs = Fox.Control.scan step ~init:(Value.of_float 0.) x in
    outputs
  in
  let check fn =
    require_does_raise (fun () ->
      Fox.shard_map ~client ~mesh ~input ~output:input ~donate:(fun x -> [ x ]) fn inputs)
  in
  check scanned;
  [%expect {| ("Fox.shard_map: collective uses another mesh" (name data)) |}];
  let%fox replayed (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Group.all_gather ~axis:(Mesh.axis other ~name:"data") ~replay_in_remat:true x
    |> Value.sum ~dims:(`Just [ 0 ]) ~keep_dims:false
  in
  check replayed;
  [%expect {| ("Fox.shard_map: collective uses another mesh" (name data)) |}];
  let%fox guarded (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    let%fox choose (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
      let index = Group.axis_index ~axis:(Mesh.axis other ~name:"data") () in
      let on_true = Value.add x x in
      let mask =
        Value.eq index (Value.of_i64 #0L) |> Value.broadcast ~dims:(Value.dims x)
      in
      Value.select ~mask ~on_true ~on_false:x
    in
    let predicate = Value.eq (Fox.Parallel.axis_index ()) (Value.of_i64 #0L) in
    Fox.Control.cond ~predicate ~on_true:double ~on_false:choose x
  in
  check guarded;
  [%expect {| ("Fox.shard_map: collective uses another mesh" (name data)) |}];
  let result = run ~output:input in
  show result;
  Iarray.iter result ~f:Fox_jit.release;
  [%expect
    {|
    ((Tensor (10) (dims (1)) (type_ Float))
     (Tensor (10) (dims (1)) (type_ Float)))
    |}]
;;

let%expect_test "shard_map reports its name for local inputs, captures and foreign axes" =
  let mesh = Mesh.create ~axes:[: "data", 2 :] ~devices:[: 0; 1 :] in
  let layout =
    Sharding.create
      mesh
      ~global:{ Shape.dims = [: 2 :]; type_ = T Float }
      ~axes:[: Some "data" :]
    |> Layout.leaf
  in
  let run = Fox.shard_map ~client ~mesh ~input:layout ~output:layout ~result:`Host in
  let inputs = [: vector [ 1. ]; vector [ 2. ] :] in
  require_does_raise (fun () -> run average [: inputs.:(0) :]);
  [%expect {| (Invalid_argument "Fox.shard_map: expected 2 local inputs, got 1") |}];
  let other = Mesh.create ~axes:[: "tensor", 2 :] ~devices:[: 0; 1 :] in
  let%fox sum (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Group.psum ~axis:(Mesh.axis other ~name:"tensor") x
  in
  require_does_raise (fun () -> run sum inputs);
  [%expect {| ("Fox.shard_map: collective uses another mesh" (name tensor)) |}];
  let captured = Fox_jit.device_put ~client inputs.:(0) in
  let%fox add (x : (Value.t[@shape [ n ]])) : (Value.t[@shape [ n ]]) =
    Value.add x captured
  in
  require_does_raise (fun () -> run add inputs);
  Fox_jit.release captured;
  [%expect
    {|
    (Invalid_argument
     "Fox.shard_map: pass device values as inputs instead of capturing them")
    |}]
;;

let%expect_test "a traced local input rejects the whole call before tracing or uploading" =
  let mesh = Mesh.create ~axes:[: "data", 2 :] ~devices:[: 0; 1 :] in
  let layout =
    Sharding.create mesh ~global:{ Shape.dims = [::]; type_ = T Float } ~axes:[::]
    |> Layout.leaf
  in
  let traces = ref 0 in
  let transfers = Transfers.create () in
  let captured = vector (List.init 256 ~f:Float.of_int) in
  let%fox add (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Int.incr traces;
    Value.add x (Value.sum captured)
  in
  let nested run =
    let%fox outer (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
      (run [: Value.of_float 1.; x :]).:(0)
    in
    require_does_raise (fun () -> Fox.jit ~client ~result:`Host outer (Value.of_float 2.));
    print_s
      [%message "" ~traces:(!traces : int) ~uploads:(Transfers.uploads transfers : int)]
  in
  let shard =
    Fox.shard_map ~client ~mesh ~input:layout ~output:layout ~transfers ~result:`Host add
  in
  nested shard;
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    ((traces  0)
     (uploads 0))
    |}];
  nested (Fox.pmap ~client ~transfers ~result:`Host add);
  [%expect
    {|
    (Invalid_argument
     "Fox: expected a concrete tensor. A traced value cannot be used outside its trace. Call compiled functions outside other transformations, as in jit (grad f).")
    ((traces  0)
     (uploads 0))
    |}];
  show (shard [: Value.of_float 1.; Value.of_float 2. :]);
  print_s [%message "" ~traces:(!traces : int)];
  [%expect {|
    ((Tensor 32641 Float)
     (Tensor 32642 Float))
    (traces 1)
    |}]
;;

let%expect_test "each replica checks every step and reports a shared failure" =
  let%fox gather (ids : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let table = vector [ 2.; 3.; 5. ] in
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let x = Value.gather table ~dim:0 ~indices:input |> Fox.Parallel.psum in
      ~carry:(Value.add carry x), ~output:()
    in
    let ~carry, ~outputs:() = Fox.Control.scan step ~init:(Value.of_float 0.) ids in
    carry
  in
  let run = Fox.pmap ~client ~result:`Host gather in
  let first = Value.indices [: 0; 1; 2 :] in
  let valid = [: first; Value.indices [: 1; 1; 2 :] :] in
  show (run valid);
  [%expect {|
    ((Tensor 21 Float)
     (Tensor 21 Float))
    |}];
  require_does_raise (fun () -> run [: first; Value.indices [: 0; 3; 2 :] :]);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  show (run valid);
  [%expect {|
    ((Tensor 21 Float)
     (Tensor 21 Float))
    |}]
;;

let%expect_test "a checkpointed scan retains its collective without replay" =
  let%fox energy (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      let sum = Fox.Parallel.psum input in
      ~carry:Value.O.(carry + (sum * sum)), ~output:()
    in
    let ~carry, ~outputs:() =
      Fox.Control.scan (Fox.remat step) ~init:(Value.of_float 0.) x
    in
    carry
  in
  let grad = Fox.grad energy in
  let run = Fox.pmap ~client ~result:`Host grad in
  show (run [: vector [ 1.; 2. ]; vector [ 3.; 4. ] :]);
  [%expect
    {|
    ((Tensor (16 24) (dims (2)) (type_ Float))
     (Tensor (16 24) (dims (2)) (type_ Float)))
    |}];
  let expr =
    Fox_effect.Private.with_axis_size ~replicas:2 ~f:(fun () ->
      Fox.Fn.trace grad ~in_tree_def:(Value.tree_def ~dims:[: 2 :]))
  in
  List.iter expr.regions ~f:(fun r ->
    let ~reverse, ~body =
      match r.body with
      | Scan { reverse; body; steps = _; items = _; carry = _ } -> ~reverse, ~body
      | Cond _ -> failwith "expected a scan"
    in
    let collectives = List.count body.equations ~f:(fun e -> Op.is_collective e.op) in
    print_s [%message (reverse : bool) (collectives : int)]);
  [%expect
    {|
    ((reverse     false)
     (collectives 1))
    ((reverse     true)
     (collectives 1))
    |}]
;;

let%expect_test "a divergent branch rejects a collective even inside a scan" =
  let%fox choose (xs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let%fox reduce (inputs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
      let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
        : carry:(Value.t[@shape []]) * output:unit
        =
        ~carry:(Value.add carry (Fox.Parallel.psum input)), ~output:()
      in
      let ~carry, ~outputs:() = Fox.Control.scan step ~init:(Value.of_float 0.) inputs in
      carry
    in
    let%fox local_sum (inputs : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
      Value.sum inputs ~dims:`All ~keep_dims:false
    in
    let predicate = Value.eq (Fox.Parallel.axis_index ()) (Value.of_i64 #0L) in
    Fox.Control.cond ~predicate ~on_true:reduce ~on_false:local_sum xs
  in
  let run = Fox.pmap ~client ~result:`Host choose in
  require_does_raise (fun () -> run [: vector [ 1.; 2. ]; vector [ 3.; 4. ] :]);
  [%expect
    {|
    (Invalid_argument
     "Fox.Control.cond: put collectives outside data-dependent branches")
    |}]
;;

let%expect_test "different local branches contribute only their own index checks" =
  let%fox choose (index : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox read (i : (Value.t[@shape []])) : (Value.t[@shape []]) =
      Value.gather (vector [ 2.; 4. ]) ~dim:0 ~indices:i
    in
    let%fox skip (_ : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.of_float 8. in
    let predicate = Value.eq (Fox.Parallel.axis_index ()) (Value.of_i64 #0L) in
    Fox.Control.cond ~predicate ~on_true:read ~on_false:skip index |> Fox.Parallel.psum
  in
  let run = Fox.pmap ~client ~result:`Host choose in
  let good = Value.of_i64 #1L in
  let bad = Value.of_i64 #2L in
  show (run [: good; bad :]);
  [%expect {|
    ((Tensor 12 Float)
     (Tensor 12 Float))
    |}];
  require_does_raise (fun () -> run [: bad; good :]);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;
