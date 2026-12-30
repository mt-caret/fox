open! Core
open! Ox
open! Fox_core

(* A serial torch.autograd recurrence produces the values below. Two heads share the same
   read/write vectors. The large negative decay drops almost all prior state without
   introducing infinities into the pullback. *)
let%expect_test "SSD factors across blocks, including a short final block" =
  let matrix ~dims rows =
    Tensor.of_list2_exn Float rows |> Tensor.reshape ~dims |> Value.of_tensor
  in
  let log_decay =
    matrix
      ~dims:[: 1; 2; 5 :]
      [ [ -0.1; -0.2; -120.; -0.3; -0.4 ]; [ -1.; -0.2; -0.05; -0.5; -1. ] ]
  in
  let vectors = matrix ~dims:[: 1; 5; 2 :] in
  let write =
    vectors [ [ 1.; 0.3 ]; [ 0.7; -0.2 ]; [ 0.3; 0.5 ]; [ 0.1; 0.9 ]; [ 0.8; 0.6 ] ]
  in
  let read =
    vectors [ [ 0.2; 0.7 ]; [ -0.9; 0.1 ]; [ 0.5; -0.8 ]; [ 0.6; 0.6 ]; [ 0.1; -0.5 ] ]
  in
  let dims = [: 1; 2; 5; 1 :] in
  let x =
    Tensor.init Float ~dims ~f:(fun ix -> Float.of_int ((5 * ix.:(1)) + ix.:(2) + 1))
    |> Value.of_tensor
  in
  let cotangents = Tensor.Typed.ones ~dims |> Value.of_typed_tensor in
  let run ~block =
    let f = Fox.jit ~result:`Host (Fox.vjp (Ssd.scan ~block)) in
    let ~value:y, ~cotangent:(~log_decay:da, ~write:db, ~read:dc, dx) =
      f ~log_decay ~write ~read x ~cotangents
    in
    [ "output", y; "d_log_decay", da; "d_write", db; "d_read", dc; "d_input", dx ]
    |> List.map ~f:(fun (name, v) -> name, Value.to_tensor_exn v)
  in
  let reference = run ~block:2 in
  let rounded =
    List.map reference ~f:(fun (name, t) ->
      ( name
      , Tensor.to_typed_exn Float t
        |> Tensor.Typed.map Float ~f:(fun x -> Float.round_decimal ~decimal_digits:4 x)
        |> Tensor.of_typed
        |> Tensor.reshape ~dims:[: -1 :] ))
  in
  print_s [%sexp (rounded : (string * Tensor.t) list)];
  [%expect
    {|
    ((output
      (0.41 -2.0123 -0.75 3.4668 -2.6075 2.46 -8.8238 2.6108 11.1513 -3.8491))
     (d_log_decay (0 -0.7123 0 0.739 -1.5075 0 -0.9003 8.2335 5.5591 -1.6491))
     (d_write
      (0.3832 2.9141 -2.1989 -2.7466 10.0723 -6.1926 8.3992 4.8039 1.5 -7.5))
     (d_read
      (7 2.1 12.0311 -0.0807 12.6338 5.5701 9.0837 15.2799 15.6643 16.046))
     (d_input
      (-0.3023 -0.65 -0.0037 0.3051 -0.22 0.2599 0.0443 -0.008 0.4381 -0.22)))
    |}];
  let equivalent ~block =
    List.for_all2_exn reference (run ~block) ~f:(fun (_, a) (_, b) -> Tensor.allclose a b)
  in
  print_s
    [%message
      "" ~serial:(equivalent ~block:1 : bool) ~single_block:(equivalent ~block:5 : bool)];
  [%expect {| ((serial true) (single_block true)) |}]
;;
