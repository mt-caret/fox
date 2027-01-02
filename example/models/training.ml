open! Core
open! Fox_core

type 'a t =
  { forward : params:Layers.params -> ('a -> Value.t) Fox.Fn.t
  ; train : int -> inputs:'a * targets:Value.t
  ; validation : inputs:'a * targets:Value.t
  ; steps : int
  ; learning_rate : float
  }

let labels ~classes ids =
  let count = ref 0 in
  Tensor.Typed.iter (Tensor.to_typed_exn Int64 ids) ~f:(fun id ->
    match Int64.to_int id with
    | Some -1 -> ()
    | Some i when i >= 0 && i < classes -> Int.incr count
    | None | Some _ -> raise_s [%message "Invalid class ID" (id : int64) (classes : int)]);
  if !count = 0 then invalid_arg "A batch needs at least one unmasked label";
  Value.of_tensor ids
;;

let%fox sparse_loss
  ~(targets : (Value.t[@shape prefix]))
  (logits : (Value.t[@shape prefix @ [ classes ]]))
  : (Value.t[@shape []])
  =
  (Fox_loss.Sparse.cross_entropy ~ignore_index:(-1) () [@fox]) ~targets logits
;;

let%fox sparse_accuracy
  ~(targets : (Value.t[@shape prefix]))
  (logits : (Value.t[@shape prefix @ [ classes ]]))
  : (Value.t[@shape []])
  =
  (Fox_loss.Sparse.accuracy ~ignore_index:(-1) () [@fox]) ~targets logits
;;

let%expect_test "labels retain the integer mask" =
  labels ~classes:3 (Tensor.indices [: 1; -1; 0 :])
  |> Value.to_tensor_exn
  |> [%sexp_of: Tensor.t]
  |> print_s;
  [%expect {| (1 -1 0) |}]
;;

let%expect_test "stable cross-entropy and accuracy ignore masked rows" =
  let targets = labels ~classes:2 (Tensor.indices [: 0; -1; 1 :]) in
  let logits =
    Tensor.of_list2_exn
      Float32
      [ [ 1000.0s; 1000.0s ]; [ 1000.0s; -1000.0s ]; [ -1000.0s; -1000.0s ] ]
    |> Value.of_tensor
  in
  let ~value:loss, ~gradient =
    eval ~f:(fun () ->
      grad_and_value' ~f:(fun x -> (sparse_loss [@fox]) ~targets x) ~x:logits)
  in
  let accuracy = eval ~f:(fun () -> (sparse_accuracy [@fox]) ~targets logits) in
  print_s [%message (loss : Value.t) (accuracy : Value.t) (gradient : Value.t)];
  [%expect
    {|
    ((loss (Tensor 0.693147182 Float32)) (accuracy (Tensor 0.5 Float32))
     (gradient
      (Tensor ((-0.25 0.25) (0 0) (0.25 -0.25)) (dims (3 2)) (type_ Float32))))
    |}]
;;

let%expect_test "invalid batches cannot silently produce a zero denominator" =
  let check ids =
    Expect_test_helpers_core.require_does_raise (fun () ->
      labels ~classes:2 (Tensor.indices ids))
  in
  check [: -1 :];
  [%expect {| (Invalid_argument "A batch needs at least one unmasked label") |}];
  check [::];
  [%expect {| (Invalid_argument "A batch needs at least one unmasked label") |}]
;;

let%expect_test "out-of-range Int64 labels receive the same class ID error" =
  let check id =
    Expect_test_helpers_core.require_does_raise (fun () ->
      labels ~classes:2 (Tensor.of_list Int64 [ id ]))
  in
  check Int64.min_value;
  [%expect
    {|
    ("Invalid class ID"
      (id      -9223372036854775808)
      (classes 2))
    |}];
  check (-2L);
  [%expect {|
    ("Invalid class ID"
      (id      -2)
      (classes 2))
    |}];
  check 2L;
  [%expect {|
    ("Invalid class ID"
      (id      2)
      (classes 2))
    |}];
  check Int64.max_value;
  [%expect
    {|
    ("Invalid class ID"
      (id      9223372036854775807)
      (classes 2))
    |}]
;;

let%expect_test "cross entropy keeps batch and sequence axes distinct" =
  let logits = Layers.weight ~seed:1 [: 2; 3; 4 :] in
  let targets = Value.indices [: 0; 1; 2; 3; 2; 1 :] in
  Expect_test_helpers_core.require_does_raise (fun () ->
    eval ~f:(fun () -> (sparse_loss [@fox]) ~targets logits));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function sparse_loss"
     ("Fox shape prefix mismatch"
       (path   logits)
       (prefix prefix)
       (expected (6))
       (actual (2 3))))
    |}]
;;
