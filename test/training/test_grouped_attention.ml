open! Core
open! Fox_core
open! Expect_test_helpers_core

let%fox repeat_heads
  ~(query : (Value.t[@shape [ batch; time; q_heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  : (Value.t[@shape [ batch; time; q_heads; depth ]])
  =
  let heads = (Value.dims query).:(2) in
  let group = heads / (Value.dims key).:(2) in
  let indices = Value.indices (Iarray.init heads ~f:(fun i -> i / group)) in
  let swap = Value.permute ~axes:[: 0; 2; 1; 3 :] in
  let repeat x = Value.gather x ~dim:2 ~indices |> swap in
  (Fox_nn.scaled_dot_product_attention ~causal:true () [@fox])
    ~query:(swap query)
    ~key:(repeat key)
    ~value:(repeat value)
  |> swap
;;

let sample ~heads ~phase =
  Tensor.init Float ~dims:[: 2; 4; heads; 3 :] ~f:(fun i ->
    Float.sin (Float.of_int (phase + i.:(0) + (3 * i.:(1)) + (5 * i.:(2)) + i.:(3))))
  |> Value.of_tensor
;;

let close ~expected actual =
  Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual)
;;

let%expect_test "packed query rows agree with explicit KV repetition in both directions" =
  let compare ~kv_heads =
    let query = sample ~heads:4 ~phase:3 in
    let key = sample ~heads:kv_heads ~phase:1 in
    let value = sample ~heads:kv_heads ~phase:0 in
    let cotangents = sample ~heads:4 ~phase:2 in
    let tangents = ~query:cotangents, ~key:value, ~value:key in
    let explicit = repeat_heads in
    let grouped = Fox_nn.grouped_causal_attention () in
    let ~value:y, ~cotangent:(~query:dq, ~key:dk, ~value:dv) =
      eval ~f:(fun () -> (Fox.vjp explicit [@fox]) ~query ~key ~value ~cotangents)
    in
    let ~value:_, ~tangent:dy =
      eval ~f:(fun () -> (Fox.jvp explicit [@fox]) ~query ~key ~value ~tangents)
    in
    let ~value:output, ~cotangent:(~query:q, ~key:k, ~value:v) =
      Fox.jit ~result:`Host (Fox.vjp grouped) ~query ~key ~value ~cotangents
    in
    let ~value:eager, ~tangent =
      eval ~f:(fun () -> (Fox.jvp grouped [@fox]) ~query ~key ~value ~tangents)
    in
    print_s
      [%message
        (kv_heads : int)
          ~eager:(close ~expected:y eager : bool)
          ~compiled:(close ~expected:y output : bool)
          ~jvp:(close ~expected:dy tangent : bool)
          ~dquery:(close ~expected:dq q : bool)
          ~dkey:(close ~expected:dk k : bool)
          ~dvalue:(close ~expected:dv v : bool)]
  in
  compare ~kv_heads:2;
  [%expect
    {|
    ((kv_heads 2)
     (eager    true)
     (compiled true)
     (jvp      true)
     (dquery   true)
     (dkey     true)
     (dvalue   true))
    |}];
  compare ~kv_heads:1;
  [%expect
    {|
    ((kv_heads 1)
     (eager    true)
     (compiled true)
     (jvp      true)
     (dquery   true)
     (dkey     true)
     (dvalue   true))
    |}];
  compare ~kv_heads:4;
  [%expect
    {|
    ((kv_heads 4)
     (eager    true)
     (compiled true)
     (jvp      true)
     (dquery   true)
     (dkey     true)
     (dvalue   true))
    |}]
;;

let row ~dims xs = Tensor.of_list Float xs |> Tensor.reshape ~dims |> Value.of_tensor
let flat x = Value.to_tensor_exn x |> Tensor.reshape ~dims:[: -1 :]

let%expect_test "explicit visibility, different lengths, and an empty row" =
  let mask =
    Tensor.of_list Bool [ true; false; true; false; false; false ]
    |> Tensor.reshape ~dims:[: 1; 2; 3 :]
    |> Value.of_tensor
  in
  let%fox masked
    ~(query : (Value.t[@shape [ 1; 2; 2; 1 ]]))
    ~(key : (Value.t[@shape [ 1; 3; 1; 1 ]]))
    ~(value : (Value.t[@shape [ 1; 3; 1; 1 ]]))
    : (Value.t[@shape [ 1; 2; 2; 1 ]])
    =
    (Fox_nn.grouped_attention () [@fox]) ~mask ~query ~key ~value
  in
  let keys = [: 1; 3; 1; 1 :] in
  let queries = [: 1; 2; 2; 1 :] in
  let ~value:output, ~cotangent:(~query, ~key, ~value) =
    Fox.jit
      ~result:`Host
      (Fox.vjp masked)
      ~query:(Value.of_tensor (Tensor.zeros ~dims:queries))
      ~key:(row ~dims:keys [ 1.; 0.; -1. ])
      ~value:(row ~dims:keys [ 2.; 6.; 12. ])
      ~cotangents:(row ~dims:queries [ 1.; 2.; 4.; 8. ])
  in
  print_s [%message "" ~output:(flat output : Tensor.t)];
  [%expect {| (output (7 7 0 0)) |}];
  print_s
    [%message
      ""
        ~dquery:(flat query : Tensor.t)
        ~dkey:(flat key : Tensor.t)
        ~dvalue:(flat value : Tensor.t)];
  [%expect
    {|
    ((dquery (-5 -10 0 0))
     (dkey   (0   0 0))
     (dvalue (1.5 0 1.5)))
    |}]
;;

let%expect_test "KV gradients sum all the query heads in each group" =
  let zeros heads = Value.of_tensor (Tensor.zeros ~dims:[: 1; 1; heads; 1 :]) in
  let run = Fox.jit ~result:`Host (Fox.vjp (Fox_nn.grouped_causal_attention ())) in
  let ~value:result, ~cotangent:(~query:_, ~key:_, ~value:pullback) =
    run
      ~query:(zeros 4)
      ~key:(zeros 2)
      ~value:(row ~dims:[: 1; 1; 2; 1 :] [ 7.; 9. ])
      ~cotangents:(row ~dims:[: 1; 1; 4; 1 :] [ 1.; 2.; 4.; 8. ])
  in
  print_s
    [%message "" ~result:(flat result : Tensor.t) ~dvalue:(flat pullback : Tensor.t)];
  [%expect {| ((result (7 7 9 9)) (dvalue (3 12))) |}]
;;

let%expect_test "a zero or non-dividing KV head count fails before grouping" =
  let run ~heads =
    let query = sample ~heads:4 ~phase:0 in
    let key = sample ~heads ~phase:0 in
    require_does_raise (fun () ->
      eval ~f:(fun () ->
        (Fox_nn.grouped_causal_attention () [@fox]) ~query ~key ~value:key))
  in
  run ~heads:0;
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function grouped_causal_attention"
     ("Fox requirement failed"
       (lhs (Var kv_heads))
       (relation Greater)
       (rhs (Const 0))
       (left  0)
       (right 0)))
    |}];
  run ~heads:3;
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function grouped_causal_attention"
     ("Fox requirement failed"
       (lhs (
         Mod
         (Var q_heads)
         (Var kv_heads)))
       (relation Equal)
       (rhs (Const 0))
       (left  1)
       (right 0)))
    |}]
;;
