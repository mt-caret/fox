open! Core
open! Fox_core

let table =
  Tensor.of_list2_exn Float [ [ 1.; 10. ]; [ 2.; 20. ]; [ 3.; 30. ]; [ 4.; 40. ] ]
  |> Value.of_tensor
;;

let ids rows = Tensor.of_list2_exn Int64 rows |> Value.of_tensor

let%expect_test "token batches reuse a compiled lookup and its sparse gradient" =
  let f (table, indices) =
    grad_and_value' ~x:table ~f:(fun table ->
      Value.gather table ~dim:0 ~indices |> Value.sum)
  in
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Value.Tuple2)
         (module Value.With_gradient)
         ~print_hlo:true
         ~f
         ())
  in
  let batch indices =
    let ~value:loss, ~gradient = run (table, ids indices) in
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    compilations, Value.to_float_exn loss, Value.to_tensor_exn gradient
  in
  let show indices = print_s [%sexp (batch indices : int * float * Tensor.t)] in
  show [ [ 2L; 1L ]; [ 2L; 0L ] ];
  [%expect {| (1 99 ((1 1) (1 1) (2 2) (0 0))) |}];
  show [ [ 0L; 3L ]; [ 3L; 0L ] ];
  [%expect {| (0 110 ((2 2) (0 0) (0 0) (2 2))) |}];
  show [ [ 0L; 1L ] ];
  [%expect {| (1 33 ((1 1) (1 1) (0 0) (0 0))) |}]
;;

let%expect_test "index tensors replace an axis, including scalar and empty indices" =
  let f indices = Value.gather table ~dim:(-1) ~indices in
  let run = Staged.unstage (Fox_jit.jit' ~f ()) in
  let check indices =
    let eager = eval ~f:(fun () -> f indices) |> Value.to_tensor_exn in
    let jit = run indices |> Value.to_tensor_exn in
    let torch =
      Fox_torch.Pytorch.handle ~f:(fun () -> f indices) |> Value.to_tensor_exn
    in
    assert (Tensor.allclose eager jit && Tensor.allclose eager torch);
    print_s [%sexp (eager : Tensor.t)]
  in
  check (Value.of_tensor (Tensor.of_lit Int64 1L));
  [%expect {| (10 20 30 40) |}];
  check (ids [ [ 1L; 0L ]; [ 0L; 1L ] ]);
  [%expect
    {|
    (((10 1) (1 10)) ((20 2) (2 20)) ((30 3) (3 30)) ((40 4) (4 40)))
    |}];
  check (ids [ []; [] ]);
  [%expect {| ((dims (4 2 0))) |}]
;;

let%test_unit "types distinguish equally shaped cache entries" =
  let identity = Staged.unstage (Fox_jit.jit' ~f:Fn.id ()) in
  let roundtrip input =
    let actual = identity (Value.of_tensor input) |> Value.to_tensor_exn in
    assert (Tensor.allclose input actual)
  in
  roundtrip (Tensor.of_list Float [ 1.; 0. ]);
  roundtrip (Tensor.of_list Bool [ true; false ]);
  roundtrip (Tensor.of_list Int64 [ Int64.min_value; Int64.max_value ]);
  roundtrip (Tensor.of_list Float [ 10.; 3. ])
;;

let reject f =
  match f () with
  | exception Invalid_argument _ -> ()
  | value -> raise_s [%message "Accepted out-of-bounds indices" (value : Value.t)]
;;

let%test_unit "check direct and computed bounds on cache hits across all backends" =
  let check f =
    let jit = Staged.unstage (Fox_jit.jit' ~f ()) in
    let check_run run =
      let valid = Value.indices [: 0; 3 :] in
      let first = run valid |> Value.to_tensor_exn in
      List.iter [ -1L; 4L; Int64.min_value; Int64.max_value ] ~f:(fun bad ->
        let indices = Value.of_tensor (Tensor.of_list Int64 [ bad; 0L ]) in
        reject (fun () -> run indices));
      assert (Tensor.allclose first (run valid |> Value.to_tensor_exn))
    in
    check_run (fun i -> eval ~f:(fun () -> f i));
    check_run (fun i -> Fox_torch.Pytorch.handle ~f:(fun () -> f i));
    check_run jit
  in
  let gather indices = Value.gather table ~dim:0 ~indices in
  let scatter indices =
    Value.scatter_add
      (Value.of_tensor (Tensor.of_list Float [ 1.; 2. ]))
      ~dim:0
      ~indices
      ~size:4
  in
  List.iter [ gather; scatter ] ~f:(fun f ->
    check f;
    check (fun ids -> f (Value.reshape ids ~dims:[: 2 :])))
;;

let%expect_test "boolean inputs can select runtime IDs before a gather" =
  let f (mask, ids) =
    let indices = Value.select ~mask ~on_true:ids ~on_false:(Value.indices [: 1; 0 :]) in
    Value.gather table ~dim:0 ~indices
  in
  let run = Staged.unstage (Fox_jit.jit (module Value.Tuple2) (module Value) ~f ()) in
  let batch bit =
    Value.of_tensor (Tensor.of_list Bool [ bit; true ]), Value.indices [: 100; 2 :]
  in
  reject (fun () -> run (batch true));
  let result = run (batch false) |> Value.to_tensor_exn in
  print_s [%sexp (result : Tensor.t)];
  [%expect {| ((2 20) (3 30)) |}]
;;

let%expect_test "unchecked gather and scatter clamp in int64 and remain adjoints" =
  let floats values = Tensor.of_list Float values in
  let x = floats [ 2.; 3.; 5. ] in
  let indices =
    Tensor.of_list Int64 [ Int64.min_value; -1L; 0L; 1L; 2L; 3L; Int64.max_value ]
  in
  let updates = floats [ 1.; 2.; 4.; 8.; 16.; 32.; 64. ] in
  let run eval_op =
    let gathered = eval_op (Op.Gather { value = x; dim = 0; indices }) in
    let scattered =
      eval_op (Op.Scatter_add { value = updates; dim = 0; indices; size = 3 })
    in
    gathered, scattered
  in
  let eager = run Tensor.For_testing.eval_unchecked in
  let torch =
    let module Torch = Fox_torch.Pytorch in
    run (fun op ->
      Op.map op ~f:Torch.of_tensor |> Torch.For_testing.eval_unchecked |> Torch.to_tensor)
  in
  let jit =
    (* Trace the actual pullback, so the test also checks which transpose Fox generates. *)
    let input = Value.of_tensor x, Value.of_tensor indices in
    let expr =
      build_expr
        (module Value.Tuple2)
        (module Value.Tuple2)
        ~in_tree_def:(Value.Tuple2.tree_of_t input |> Value_tree.to_def)
        ~f:(fun (primal, indices) ->
          let gathered, pullback = vjp' ~primal ~f:(Value.gather ~dim:0 ~indices) in
          gathered, pullback (Value.of_tensor updates))
    in
    let args =
      Value.Tuple2.tree_of_t input
      |> Value_tree.flatten
      |> List.map ~f:Value.to_tensor_exn
    in
    let consts = Map.data expr.consts |> List.map ~f:Value.to_tensor_exn in
    let outputs = Fox_jit.For_testing.compile_unchecked expr args consts in
    outputs.:(0), outputs.:(1)
  in
  let dot a b = Tensor.mul a b |> Tensor.sum |> Tensor.item_exn Float in
  List.iter [ eager; torch; jit ] ~f:(fun (gathered, scattered) ->
    assert (Tensor.allclose gathered (fst eager));
    assert (Tensor.allclose scattered (snd eager));
    [%test_eq: float] (dot gathered updates) (dot x scattered));
  print_s [%sexp (eager : Tensor.t * Tensor.t)];
  [%expect {| ((2 2 2 3 5 5 5) (7 8 112)) |}]
;;
