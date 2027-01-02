open! Core
open! Expect_test_helpers_core
open! Fox
module T = Fox_torch.Pytorch

let negate =
  Primitive.declare
    ~name:"negate"
    (module Unit)
    ~infer:(fun () -> function
      | [: { Shape.type_ = T Float; _ } as shape :] -> Ok shape
      | _ -> Or_error.error_string "Expected one Float operand")
    [: Implements
         (T.Primitive.backend, fun () ~device:_ args -> Torch.Tensor.neg args.:(0))
    :]
;;

let%fox apply (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) =
  Primitive.call negate ~static:() ~operands:[: x :]
;;

let%expect_test "a standalone Torch implementation on both Torch paths" =
  let input = Value.of_tensor (Tensor.of_list Float [ -3.; 5. ]) in
  let f () = (apply [@fox]) input in
  let show x = print_s [%sexp (Value.to_tensor_exn x : Tensor.t)] in
  show (T.handle ~f);
  [%expect {| (3 -5) |}];
  show (T.handle_on_device ~device:Cpu ~f);
  [%expect {| (3 -5) |}];
  require_does_raise (fun () -> eval ~f);
  [%expect
    {| ("Missing primitive implementation" (primitive (negate ())) (backend eager)) |}]
;;

let%expect_test "on-device evaluation checks the Torch result against the declared shape" =
  let wrong =
    Primitive.declare
      ~name:"wrong"
      (module Unit)
      ~infer:(fun () _ -> Ok { Shape.dims = [::]; type_ = T Float })
      [: Implements (T.Primitive.backend, fun () ~device:_ args -> args.:(0)) :]
  in
  let input = Value.of_tensor (Tensor.of_list Float [ 1. ]) in
  require_does_raise (fun () ->
    T.handle_on_device ~device:Cpu ~f:(fun () ->
      Primitive.call wrong ~static:() ~operands:[: input :]));
  [%expect
    {|
    ("Incorrect Torch primitive result"
      (primitive (wrong ()))
      (expected ((dims ()) (type_ Float)))
      (actual ((dims (1)) (type_ Float))))
    |}]
;;
