open! Core
open! Fox_core

let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let matrix xs = Value.of_tensor (Tensor.of_list2_exn Float xs)

let check actual expected =
  assert (Tensor.allclose (Value.to_tensor_exn actual) (Value.to_tensor_exn expected))
;;

let%test_unit "a tied embedding matrix receives gradients from repeated row lookups" =
  let weight = matrix [ [ 0.; 1. ]; [ 2.; 3. ] ] in
  let indices = Value.indices [: 0; 1; 0 :] in
  let gradient =
    eval ~f:(fun () ->
      grad' ~x:weight ~f:(fun weight -> Fox_nn.embedding ~weight indices |> Value.sum))
  in
  check gradient (matrix [ [ 2.; 2. ]; [ 1.; 1. ] ])
;;

let%test_unit "causal attention shares a mask but respects per-head values" =
  let dims = [: 1; 2; 2; 1 :] in
  let query = Value.of_tensor (Tensor.zeros ~dims) in
  let f value =
    Fox_nn.scaled_dot_product_attention ~causal:true ~query ~key:query ~value ()
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let reshape xs = Tensor.reshape (Tensor.of_list Float xs) ~dims |> Value.of_tensor in
  let x = reshape [ 2.; 4.; -5.; 1. ] in
  let expected = reshape [ 2.; 3.; -5.; -2. ] in
  check (eval ~f:(fun () -> f x)) expected;
  check (run x) expected
;;

let%test_unit "linear, layer norm and ReLU validate their feature dimensions" =
  let x = vector [ 2.; 4. ] in
  let invalid f = assert (Exn.does_raise (fun () -> eval ~f)) in
  invalid (fun () -> Fox_nn.linear ~weight:x x);
  invalid (fun () -> Fox_nn.layer_norm ~bias:(vector [ 1. ]) x);
  let gradient =
    eval ~f:(fun () ->
      grad' ~x:(vector [ -1.; 0.; 1. ]) ~f:(fun x -> Fox_nn.relu x |> Value.sum))
  in
  check gradient (vector [ 0.; 0.; 1. ])
;;

let%test_unit "linear uses one matrix product across all leading dimensions" =
  let weight = matrix [ [ 1.; 0.; 1. ]; [ 0.; 2.; 1. ] ] in
  let f x = Fox_nn.linear ~weight x in
  let expr = build_expr' ~f ~in_dims:[: 2; 3; 4; 2 :] in
  let products =
    List.filter_map expr.equations ~f:(fun eq ->
      match eq.op with
      | Matmul _ -> Some (List.map (Op.to_list eq.op) ~f:Expr.Atom.dims)
      | _ -> None)
  in
  [%test_eq: int iarray list list] products [ [ [: 24; 2 :]; [: 2; 3 :] ] ]
;;

let%test_unit "linear restores leading axes and sums shared parameter gradients" =
  let module Input = Treeable.Tuple2 (Value) (Value.Tuple2) in
  let module Out = Treeable.Tuple2 (Value) (Input) in
  let reshape dims xs =
    Tensor.reshape (Tensor.of_list Float xs) ~dims |> Value.of_tensor
  in
  let dims = [: 2; 1; 2; 2 :] in
  let x = reshape dims [ 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. ] in
  let weight = matrix [ [ 1.; 0.; 1. ]; [ 0.; 2.; 1. ] ] in
  let bias = vector [ 1.; 2.; -1. ] in
  let f primals =
    let f (x, (weight, bias)) = Fox_nn.linear ~weight ~bias x in
    let y, pullback = vjp (module Input) (module Value) ~f ~primals in
    y, pullback (Value.broadcast (Value.of_float 1.) ~dims:(Value.dims y))
  in
  let run =
    Fox_jit.jit (module Input) (module Out) ~result:`Host ~f () |> Staged.unstage
  in
  let verify (y, (dx, (dw, db))) =
    check
      y
      (reshape [: 2; 1; 2; 3 :] [ 2.; 6.; 2.; 4.; 10.; 6.; 6.; 14.; 10.; 8.; 18.; 14. ]);
    check dx (reshape dims [ 2.; 3.; 2.; 3.; 2.; 3.; 2.; 3. ]);
    check dw (matrix [ [ 16.; 16.; 16. ]; [ 20.; 20.; 20. ] ]);
    check db (vector [ 4.; 4.; 4. ])
  in
  let inputs = x, (weight, bias) in
  verify (eval ~f:(fun () -> f inputs));
  verify (run inputs)
;;

let%test_unit "linear supports vectors, matrices and empty dimensions" =
  let zeros dims = Value.of_tensor (Tensor.zeros ~dims) in
  let f (x, weight) = Fox_nn.linear ~weight x in
  let run =
    Fox_jit.jit (module Value.Tuple2) (module Value) ~result:`Host ~f () |> Staged.unstage
  in
  List.iter
    [ [: 2 :], [: 2; 3 :], [: 3 :]
    ; [: 4; 2 :], [: 2; 3 :], [: 4; 3 :]
    ; [: 2; 0; 2 :], [: 2; 3 :], [: 2; 0; 3 :]
    ; [: 2; 4; 0 :], [: 0; 3 :], [: 2; 4; 3 :]
    ; [: 2; 4; 2 :], [: 2; 0 :], [: 2; 4; 0 :]
    ]
    ~f:(fun (dims, weight, output) ->
      let inputs = zeros dims, zeros weight in
      check (eval ~f:(fun () -> f inputs)) (zeros output);
      check (run inputs) (zeros output))
;;

let%test_unit "linear and both attention products preserve their requested precision" =
  let weight = matrix [ [ 1.; 0. ]; [ 0.; 1. ] ] in
  let f x =
    let x = Fox_nn.linear ~precision:`High ~weight x in
    Fox_nn.scaled_dot_product_attention ~precision:`Highest ~query:x ~key:x ~value:x ()
  in
  let expr = build_expr' ~f ~in_dims:[: 2; 3; 2 :] in
  let products =
    List.filter_map expr.equations ~f:(fun eq ->
      match eq.op with
      | Matmul { precision; lhs = _; rhs = _ } -> Some precision
      | _ -> None)
  in
  [%test_eq: Matmul_precision.t list] products [ `High; `Highest; `Highest ]
;;
