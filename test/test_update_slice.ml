open! Core
open! Ox
open! Expect_test_helpers_core
open! Fox_core

let row xs = Tensor.of_list Float xs |> Value.of_tensor
let base = row [ 1.; 2.; 3.; 4. ]
let update = row [ 7.; 8. ]

let%fox splice
  ~(base : (Value.t[@shape [ n ]]))
  ~(update : (Value.t[@shape [ width ]]))
  ~(start : (Value.t[@shape []]))
  : (Value.t[@shape [ n ]])
  =
  Value.update_slice base ~dim:(-1) ~start ~update
;;

let%expect_test "the start is a runtime input and both fitting endpoints are valid" =
  let run = Fox.jit ~result:`Host ~print_hlo:true splice in
  let show start =
    let f () = (splice [@fox]) ~base ~update ~start in
    let compiled = run ~base ~update ~start |> Value.to_tensor_exn in
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    let eager = eval ~f |> Value.to_tensor_exn in
    let torch = Fox_torch.Pytorch.handle ~f |> Value.to_tensor_exn in
    print_s
      [%message
        (compilations : int) (compiled : Tensor.t) (eager : Tensor.t) (torch : Tensor.t)]
  in
  show (Value.of_i64 #0L);
  [%expect
    {|
    ((compilations 1)
     (compiled (7 8 3 4))
     (eager    (7 8 3 4))
     (torch    (7 8 3 4)))
    |}];
  show (Value.of_i64 #2L);
  [%expect
    {|
    ((compilations 0)
     (compiled (1 2 7 8))
     (eager    (1 2 7 8))
     (torch    (1 2 7 8)))
    |}];
  require_does_raise (fun () -> run ~base ~update ~start:(Value.of_i64 #3L));
  [%expect {| (Invalid_argument "index 3 out of bounds for size 3") |}];
  require_does_raise (fun () -> run ~base ~update ~start:(Value.of_i64 (I64.of_int (-1))));
  [%expect {| (Invalid_argument "index -1 out of bounds for size 3") |}];
  print_s [%sexp (Value.to_tensor_exn base : Tensor.t)];
  [%expect {| (1 2 3 4) |}]
;;

let%expect_test "start, update shape and element type are checked before copying" =
  let check ~start ~update =
    require_does_raise (fun () ->
      eval ~f:(fun () -> (splice [@fox]) ~base ~update ~start))
  in
  check ~start:(Value.of_float 1.) ~update;
  [%expect
    {|
    ("infer_shape: Update_slice: expected scalar Int64 start and matching types"
     (op (
       Update_slice
       (base ((dims (4)) (type_ Float)))
       (dim 0)
       (start ((dims ()) (type_ Float)))
       (update ((dims (2)) (type_ Float))))))
    |}];
  check ~start:(Value.of_i64 #0L) ~update:(row [ 0.; 0.; 0.; 0.; 0. ]);
  [%expect {| ("Invalid update slice" (base (4)) (dim 0) (update (5))) |}];
  check ~start:(Value.of_i64 #0L) ~update:(Value.indices [: 1; 2 :]);
  [%expect
    {|
    ("infer_shape: Update_slice: expected scalar Int64 start and matching types"
     (op (
       Update_slice
       (base ((dims (4)) (type_ Float)))
       (dim 0)
       (start ((dims ()) (type_ Int64)))
       (update ((dims (2)) (type_ Int64))))))
    |}]
;;

let%fox transpose
  ~(base : (Value.t[@shape [ n ]]))
  ~(update : (Value.t[@shape [ width ]]))
  ~(start : (Value.t[@shape []]))
  : result:(Value.t[@shape [ n ]])
    * dbase:(Value.t[@shape [ n ]])
    * dupdate:(Value.t[@shape [ width ]])
  =
  let%fox put ~(base : (Value.t[@shape [ n ]])) ~(update : (Value.t[@shape [ width ]]))
    : (Value.t[@shape [ n ]])
    =
    Value.update_slice base ~dim:0 ~start ~update
  in
  let ~value:result, ~cotangent:(~base:dbase, ~update:dupdate) =
    (Fox.vjp put [@fox]) ~base ~update ~cotangents:base
  in
  ~result, ~dbase, ~dupdate
;;

let%expect_test "the pullback zeros the old interval and extracts the entire new one" =
  let run = Fox.jit ~result:`Host ~check_indices:false transpose in
  let show start =
    let ~result, ~dbase, ~dupdate = run ~base ~update ~start in
    let op =
      Op.Update_slice
        { base = Value.to_tensor_exn base
        ; dim = 0
        ; start = Value.to_tensor_exn start
        ; update = Value.to_tensor_exn update
        }
    in
    let eager = Tensor.For_testing.eval_unchecked op in
    let torch =
      let module Torch = Fox_torch.Pytorch in
      Op.map op ~f:Torch.of_tensor |> Torch.For_testing.eval_unchecked |> Torch.to_tensor
    in
    let result = Value.to_tensor_exn result in
    require (Tensor.allclose result eager);
    require (Tensor.allclose result torch);
    print_s
      [%message
        (result : Tensor.t)
          ~dbase:(Value.to_tensor_exn dbase : Tensor.t)
          ~dupdate:(Value.to_tensor_exn dupdate : Tensor.t)]
  in
  show (Value.of_i64 #1L);
  [%expect
    {|
    ((result (1 7 8 4))
     (dbase  (1 0 0 4))
     (dupdate (2 3)))
    |}];
  show (Value.of_i64 I64.max_value);
  [%expect
    {|
    ((result (1 2 7 8))
     (dbase  (1 2 0 0))
     (dupdate (3 4)))
    |}];
  show (Value.of_i64 I64.min_value);
  [%expect
    {|
    ((result (7 8 3 4))
     (dbase  (0 0 3 4))
     (dupdate (1 2)))
    |}]
;;

let%expect_test "a constant operand leaves the other parameter's gradient intact" =
  let start = Value.of_i64 #1L in
  let%fox over_base (base : (Value.t[@shape [ 4 ]])) : (Value.t[@shape []]) =
    Value.sum (Value.update_slice base ~dim:0 ~start ~update)
  in
  let%fox over_update (update : (Value.t[@shape [ 2 ]])) : (Value.t[@shape []]) =
    Value.sum (Value.update_slice base ~dim:0 ~start ~update)
  in
  let dbase = Fox.jit ~result:`Host (Fox.grad over_base) base |> Value.to_tensor_exn in
  print_s [%sexp (dbase : Tensor.t)];
  [%expect {| (1 0 0 1) |}];
  let dupdate =
    Fox.jit ~result:`Host (Fox.grad over_update) update |> Value.to_tensor_exn
  in
  print_s [%sexp (dupdate : Tensor.t)];
  [%expect {| (1 1) |}]
;;

let%expect_test "a computed start is checked on each execution" =
  let%fox next (start : (Value.t[@shape []])) : (Value.t[@shape [ 4 ]]) =
    let start = Value.add start (Value.of_i64 #1L) in
    (splice [@fox]) ~base ~start ~update
  in
  let run = Fox.jit ~result:`Host next in
  print_s [%sexp (Value.to_tensor_exn (run (Value.of_i64 #1L)) : Tensor.t)];
  [%expect {| (1 2 7 8) |}];
  require_does_raise (fun () -> run (Value.of_i64 #2L));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}]
;;

let%expect_test "an overwrite applies to the tangent, including non-leading axes" =
  let%fox put ~(base : (Value.t[@shape [ 2; 3 ]])) ~(update : (Value.t[@shape [ 2; 1 ]]))
    : (Value.t[@shape [ 2; 3 ]])
    =
    Value.update_slice base ~dim:1 ~start:(Value.of_i64 #1L) ~update
  in
  let matrix x = Tensor.of_list2_exn Float x |> Value.of_tensor in
  let base = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let update = matrix [ [ 7. ]; [ 8. ] ] in
  let tangents = ~base, ~update:(matrix [ [ 0. ]; [ -1. ] ]) in
  let ~value, ~tangent = Fox.jit ~result:`Host (Fox.jvp put) ~base ~update ~tangents in
  print_s
    [%message
      ""
        ~value:(Value.to_tensor_exn value : Tensor.t)
        ~tangent:(Value.to_tensor_exn tangent : Tensor.t)];
  [%expect
    {|
    ((value (
       (1 7 3)
       (4 8 6)))
     (tangent (
       (1 0  3)
       (4 -1 6))))
    |}]
;;

let%expect_test "update a Boolean input with the result of a comparison" =
  let flags = Value.of_tensor (Tensor.of_list Bool [ true; true; false ]) in
  let f () =
    Value.update_slice
      flags
      ~dim:0
      ~start:(Value.of_i64 #1L)
      ~update:(Value.gt (Value.indices [: 0; 2 :]) (Value.indices [: 1; 1 :]))
  in
  let eager = eval ~f |> Value.to_tensor_exn in
  let module Torch = Fox_torch.Pytorch in
  let torch =
    let int64 ids = Torch.of_tensor (Tensor.indices ids) in
    let start = Value.of_i64 #1L |> Value.to_tensor_exn |> Torch.of_tensor in
    let update = Torch.Backend.gt (int64 [: 0; 2 :]) (int64 [: 1; 1 :]) in
    Torch.Backend.update_slice
      (Torch.of_tensor (Value.to_tensor_exn flags))
      ~dim:0
      ~start
      ~update
    |> Torch.to_tensor
  in
  print_s [%message (eager : Tensor.t) (torch : Tensor.t)];
  [%expect {|
    ((eager (true false true))
     (torch (true false true)))
    |}]
;;
