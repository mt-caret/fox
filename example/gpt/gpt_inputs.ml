open! Core
open! Ox
open! Fox_core

let%fox tokens (windows : (Value.t[@shape [ batch; window ]]))
  : ids:(Value.t[@shape [ batch; window - 1 ]])
    * targets:(Value.t[@shape [ batch; window - 1 ]])
  =
  let window = (Value.dims windows).:(1) in
  ( ~ids:(Value.slice windows ~dim:1 ~start:0 ~stop:(window - 1))
  , ~targets:(Value.slice windows ~dim:1 ~start:1 ~stop:window) )
;;

let%expect_test "one token upload covers both sides of the prediction" =
  let transfers = Fox_jit.Transfers.create () in
  let run = Fox.jit ~transfers ~result:`Host tokens in
  let width = 5 in
  let windows = Tensor.Typed.I64.init_flat ~dims:[: 2; width :] ~f:I64.of_int in
  let ~ids, ~targets = run (Value.of_typed_tensor windows) in
  let uploads = Fox_jit.Transfers.uploads transfers in
  print_s [%message (uploads : int) (ids : Value.t) (targets : Value.t)];
  [%expect
    {|
    ((uploads 1) (ids (Tensor ((0 1 2 3) (5 6 7 8)) (dims (2 4)) (type_ Int64)))
     (targets (Tensor ((1 2 3 4) (6 7 8 9)) (dims (2 4)) (type_ Int64))))
    |}]
;;
