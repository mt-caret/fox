open! Core
open! Fox_core
open! Expect_test_helpers_core
module Cache = Fox_nn.Kv_cache

let empty ~capacity = Cache.empty ~type_:Float ~batch:1 ~capacity ~kv_heads:1 ~depth:1

let row xs =
  Tensor.of_list Float xs
  |> Tensor.reshape ~dims:[: 1; List.length xs; 1; 1 :]
  |> Value.of_tensor
;;

let%fox push (cache : Cache.t) (value : (Value.t[@shape [ 1; 1; 1; 1 ]])) : Cache.t =
  (Cache.append [@fox]) cache ~key:(row [ 0. ]) ~value
;;

let%fox read (cache : Cache.t) : length:(Value.t[@shape []]) * mean:(Value.t[@shape []]) =
  let mean =
    (Cache.attend_last () [@fox]) cache ~query:(row [ 1. ]) |> Value.reshape ~dims:[::]
  in
  ~length:((Cache.length [@fox]) cache), ~mean
;;

let read = Fox.jit ~result:`Host read

let show cache =
  let ~length, ~mean = read cache in
  print_s
    [%message
      ""
        ~length:(Value.to_tensor_exn length : Tensor.t)
        ~mean:(Value.to_float_exn mean : float)]
;;

let%expect_test "each query sees the valid prefix, including its own position" =
  let step = Fox.jit ~print_hlo:true push in
  let push cache x =
    let result = step cache (row [ x ]) in
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    print_s [%message (compilations : int)];
    show result;
    result
  in
  let start = empty ~capacity:3 in
  show start;
  [%expect {|
    ((length 0)
     (mean   0))
    |}];
  let first = push start 2. in
  [%expect {|
    (compilations 1)
    ((length 1)
     (mean   2))
    |}];
  (* The length moves from a checked host literal to a computed device value. The checked
     executable is then reused at each subsequent position. *)
  let second = push first 6. in
  [%expect {|
    (compilations 1)
    ((length 2)
     (mean   4))
    |}];
  let full = push second 10. in
  [%expect {|
    (compilations 0)
    ((length 3)
     (mean   6))
    |}];
  require_does_raise (fun () -> step full (row [ 7. ]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  show full;
  [%expect {|
    ((length 3)
     (mean   6))
    |}];
  let _ = push first 20. in
  [%expect {|
    (compilations 0)
    ((length 2)
     (mean   11))
    |}]
;;

let%expect_test "overflow after donation consumes the old state" =
  let step =
    Fox.jit push ~donate:(fun (cache, _) -> Cache.tree_of_t cache |> Value_tree.flatten)
  in
  let first = Fox.jit push (empty ~capacity:2) (row [ 3. ]) in
  let full = step first (row [ 5. ]) in
  require_does_raise (fun () -> show first);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  show full;
  [%expect {|
    ((length 2)
     (mean   4))
    |}];
  require_does_raise (fun () -> step full (row [ 4. ]));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  require_does_raise (fun () -> show full);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}]
;;

let%expect_test "prefill multiple rows, then decode with two query heads per KV head" =
  let prefix = [ 1.; 2. ] in
  let cache =
    Fox.jit Cache.append (empty ~capacity:3) ~key:(row prefix) ~value:(row [ 1.; 3. ])
  in
  let query =
    Tensor.of_list Float [ 0.; Float.log 2. ]
    |> Tensor.reshape ~dims:[: 1; 1; 2; 1 :]
    |> Value.of_tensor
  in
  let run = Fox.jit ~result:`Host (Cache.attend_last ()) in
  let output t =
    let y = run t ~query |> Value.to_tensor_exn |> Tensor.reshape ~dims:[: 2 :] in
    let eager =
      eval ~f:(fun () -> (Cache.attend_last () [@fox]) t ~query)
      |> Value.to_tensor_exn
      |> Tensor.reshape ~dims:[: 2 :]
    in
    require (Tensor.allclose eager y);
    let rounded =
      Tensor.to_typed_exn Float y
      |> Tensor.Typed.map Float ~f:(Float.round_decimal ~decimal_digits:6)
      |> Tensor.of_typed
    in
    print_s [%sexp (rounded : Tensor.t)]
  in
  output cache;
  [%expect {| (2 2.333333) |}];
  let cache = Fox.jit Cache.append cache ~key:(row [ 3. ]) ~value:(row [ 7. ]) in
  output cache;
  [%expect {| (3.666667 5) |}]
;;

let%expect_test "check allocation dimensions and nonempty append widths" =
  require_does_raise (fun () -> empty ~capacity:0);
  [%expect {| ("Invalid KV cache shape" (dims (1 0 1 1))) |}];
  let append = Fox.jit Cache.append in
  require_does_raise (fun () -> append (empty ~capacity:2) ~key:(row []) ~value:(row []));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function append" (
      "Fox requirement failed"
      (lhs (Var steps))
      (relation Greater)
      (rhs (Const 0))
      (left  0)
      (right 0)))
    |}];
  let block = row [ 1.; 2. ] in
  require_does_raise (fun () -> append (empty ~capacity:1) ~key:block ~value:block);
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function append" (
      "Fox requirement failed"
      (lhs (Var steps))
      (relation Less_equal)
      (rhs (Var capacity))
      (left  2)
      (right 1)))
    |}]
;;
