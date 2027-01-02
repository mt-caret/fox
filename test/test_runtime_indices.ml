open! Core
open! Expect_test_helpers_core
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
    print_s
      [%message
        (compilations : int)
          ~loss:(Value.to_float_exn loss : float)
          ~gradient:(Value.to_tensor_exn gradient : Tensor.t)]
  in
  batch [ [ 2L; 1L ]; [ 2L; 0L ] ];
  [%expect
    {|
    ((compilations 1)
     (loss         99)
     (gradient (
       (1 1)
       (1 1)
       (2 2)
       (0 0))))
    |}];
  batch [ [ 0L; 3L ]; [ 3L; 0L ] ];
  [%expect
    {|
    ((compilations 0)
     (loss         110)
     (gradient (
       (2 2)
       (0 0)
       (0 0)
       (2 2))))
    |}];
  batch [ [ 0L; 1L ] ];
  [%expect
    {|
    ((compilations 1)
     (loss         33)
     (gradient (
       (1 1)
       (1 1)
       (0 0)
       (0 0))))
    |}]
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
    (((10 1) (1 10))
     ((20 2) (2 20))
     ((30 3) (3 30))
     ((40 4) (4 40)))
    |}];
  check (ids [ []; [] ]);
  [%expect {| ((dims (4 2 0))) |}]
;;

let%expect_test "types distinguish equally shaped cache entries" =
  let identity = Staged.unstage (Fox_jit.jit' ~f:Fn.id ~print_hlo:true ()) in
  let roundtrip input =
    let actual = identity (Value.of_tensor input) in
    let compilations =
      String.split_lines [%expect.output]
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    print_s [%message (compilations : int) (actual : Value.t)]
  in
  roundtrip (Tensor.of_list Float [ 1.; 0. ]);
  [%expect {| ((compilations 1) (actual (Tensor (1 0) (dims (2)) (type_ Float)))) |}];
  roundtrip (Tensor.of_list Bool [ true; false ]);
  [%expect
    {| ((compilations 1) (actual (Tensor (true false) (dims (2)) (type_ Bool)))) |}];
  roundtrip (Tensor.of_list Int64 [ Int64.min_value; Int64.max_value ]);
  [%expect
    {|
    ((compilations 1)
     (actual (
       Tensor (-9223372036854775808 9223372036854775807) (dims (2)) (type_ Int64))))
    |}];
  roundtrip (Tensor.of_list Float [ 10.; 3. ]);
  [%expect {| ((compilations 0) (actual (Tensor (10 3) (dims (2)) (type_ Float)))) |}]
;;

let%expect_test "check direct and computed bounds on cache hits across all backends" =
  let check ~computed f =
    let jit = Staged.unstage (Fox_jit.jit' ~f ()) in
    let check_run ~on_device run =
      let valid = Value.indices [: 0; 3 :] in
      let first = run valid |> Value.to_tensor_exn in
      let reject bad =
        let indices = Value.of_tensor (Tensor.of_list Int64 [ bad; 0L ]) in
        require_does_raise (fun () -> run indices)
      in
      (match on_device with
       | true ->
         List.iter [ -1L; 4L; Int64.min_value; Int64.max_value ] ~f:(fun bad ->
           reject bad;
           [%expect {| (Invalid_argument "Fox: index out of bounds") |}])
       | false ->
         reject (-1L);
         [%expect {| (Invalid_argument "index -1 out of bounds for size 4") |}];
         reject 4L;
         [%expect {| (Invalid_argument "index 4 out of bounds for size 4") |}];
         reject Int64.min_value;
         [%expect
           {| (Invalid_argument "index -9223372036854775808 out of bounds for size 4") |}];
         reject Int64.max_value;
         [%expect
           {| (Invalid_argument "index 9223372036854775807 out of bounds for size 4") |}]);
      assert (Tensor.allclose first (run valid |> Value.to_tensor_exn))
    in
    check_run ~on_device:false (fun i -> eval ~f:(fun () -> f i));
    check_run ~on_device:false (fun i -> Fox_torch.Pytorch.handle ~f:(fun () -> f i));
    check_run ~on_device:computed jit
  in
  let gather indices = Value.gather table ~dim:0 ~indices in
  let updates = Value.of_tensor (Tensor.of_list Float [ 1.; 2. ]) in
  let row = Value.of_tensor (Tensor.of_list Float [ 1.; 2.; 3.; 4. ]) in
  let scatter indices = Value.scatter_add updates ~dim:0 ~indices ~size:4 in
  let add indices = Value.index_add row ~dim:0 ~indices ~updates in
  let take indices = Value.take_along_axis row ~dim:0 ~indices in
  let scatter_along indices =
    Value.scatter_add_along_axis updates ~dim:0 ~indices ~size:4
  in
  List.iter [ gather; scatter; add; take; scatter_along ] ~f:(fun f ->
    check ~computed:false f;
    check ~computed:true (fun ids -> f (Value.reshape ids ~dims:[: 2 :])))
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
  require_does_raise (fun () -> run (batch true));
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  let result = run (batch false) |> Value.to_tensor_exn in
  print_s [%sexp (result : Tensor.t)];
  [%expect {|
    ((2 20)
     (3 30))
    |}]
;;

let check_clamping ~kind ~x ~indices ~updates =
  let run eval_op =
    let read, write =
      match kind with
      | `Gather ->
        ( Op.Gather { value = x; dim = 0; indices }
        , Op.Scatter_add { value = updates; dim = 0; indices; size = 3 } )
      | `Along_axis ->
        ( Op.Take_along_axis { value = x; dim = 1; indices }
        , Op.Scatter_add_along_axis { value = updates; dim = 1; indices; size = 3 } )
    in
    eval_op read, eval_op write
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
          let f =
            match kind with
            | `Gather -> Value.gather ~dim:0 ~indices
            | `Along_axis -> Value.take_along_axis ~dim:1 ~indices
          in
          let gathered, pullback = vjp' ~primal ~f in
          gathered, pullback (Value.of_tensor updates))
    in
    let args =
      Value.Tuple2.tree_of_t input
      |> Value_tree.flatten
      |> List.map ~f:Value.to_tensor_exn
    in
    let consts = Map.data expr.consts |> List.map ~f:Value.to_tensor_exn in
    let run = Staged.unstage (Fox_jit.xla_callable ~check_indices:false expr) in
    match Nonempty_list.to_list (run args consts) with
    | [ gathered; scattered ] -> gathered, scattered
    | _ -> assert false
  in
  let dot a b = Tensor.mul a b |> Tensor.sum |> Tensor.item_exn Float in
  List.iter [ eager; torch; jit ] ~f:(fun (gathered, scattered) ->
    assert (Tensor.allclose gathered (fst eager));
    assert (Tensor.allclose scattered (snd eager));
    [%test_eq: float] (dot gathered updates) (dot x scattered));
  print_s [%sexp (eager : Tensor.t * Tensor.t)]
;;

let%expect_test "unchecked gather and scatter clamp in int64 and remain adjoints" =
  check_clamping
    ~kind:`Gather
    ~x:(Tensor.of_list Float [ 2.; 3.; 5. ])
    ~indices:
      (Tensor.of_list Int64 [ Int64.min_value; -1L; 0L; 1L; 2L; 3L; Int64.max_value ])
    ~updates:(Tensor.of_list Float [ 1.; 2.; 4.; 8.; 16.; 32.; 64. ]);
  [%expect {| ((2 2 2 3 5 5 5) (7 8 112)) |}]
;;

let%expect_test "unchecked per-row indices clamp within their own row in both directions" =
  check_clamping
    ~kind:`Along_axis
    ~x:(Tensor.of_list2_exn Float [ [ 2.; 3.; 5. ]; [ 7.; 8.; 9. ] ])
    ~indices:
      (Tensor.of_list2_exn
         Int64
         [ [ -1L; 0L; 3L ]; [ Int64.max_value; Int64.min_value; 1L ] ])
    ~updates:(Tensor.of_list2_exn Float [ [ 1.; 2.; 4. ]; [ 8.; 16.; 32. ] ]);
  [%expect {|
    (((2 2 5) (9  7  8))
     ((3 0 4) (16 32 8)))
    |}]
;;

let%expect_test "a wide row permutation only replaces a scatter into zeros" =
  let%fox add
    ~(keys : (Value.t[@shape [ rows ]]))
    ~(base : (Value.t[@shape [ rows; width ]]))
    ~(updates : (Value.t[@shape [ rows; width ]]))
    : from_zero:(Value.t[@shape [ rows; width ]])
      * from_base:(Value.t[@shape [ rows; width ]])
    =
    let indices = Value.argsort keys ~dim:0 in
    let size = (Value.dims keys).:(0) in
    ( ~from_zero:(Value.scatter_add updates ~dim:0 ~indices ~size)
    , ~from_base:(Value.index_add base ~dim:0 ~indices ~updates) )
  in
  (* A full permutation of 256-wide rows qualifies for the JIT's inverse gather. *)
  let rows scale =
    Tensor.init Float ~dims:[: 3; 256 :] ~f:(fun i -> scale *. Float.of_int (i.:(0) + 1))
    |> Value.of_tensor
  in
  let keys = Value.indices [: 2; 0; 1 :] in
  let base = rows 10. in
  let updates = rows 1. in
  let run () = (add [@fox]) ~keys ~base ~updates in
  let show (~from_zero, ~from_base) =
    let column x =
      let t = Value.to_tensor_exn x in
      List.init 3 ~f:(fun i -> Tensor.get_exn Float t [: i; 0 :])
    in
    let from_zero = column from_zero in
    let from_base = column from_base in
    print_s [%message (from_zero : float list) (from_base : float list)]
  in
  show (eval ~f:run);
  [%expect {|
    ((from_zero (3  1  2))
     (from_base (13 21 32)))
    |}];
  show (Fox.jit ~result:`Host add ~keys ~base ~updates);
  [%expect {|
    ((from_zero (3  1  2))
     (from_base (13 21 32)))
    |}];
  show (Fox_torch.Pytorch.handle ~f:run);
  [%expect {|
    ((from_zero (3  1  2))
     (from_base (13 21 32)))
    |}]
;;

let%expect_test "add slices into a nonzero base and differentiate both operands" =
  let indices = ids [ [ 1L; 3L ]; [ 1L; 0L ] ] in
  let apply base =
    let updates = Value.gather base ~dim:0 ~indices in
    Value.index_add base ~dim:(-2) ~indices ~updates
  in
  let eager = eval ~f:(fun () -> apply table) |> Value.to_tensor_exn in
  let jit = Staged.unstage (Fox_jit.jit' ~f:apply ()) table |> Value.to_tensor_exn in
  let torch =
    Fox_torch.Pytorch.handle ~f:(fun () -> apply table) |> Value.to_tensor_exn
  in
  print_s [%message (eager : Tensor.t) (jit : Tensor.t) (torch : Tensor.t)];
  [%expect
    {|
    ((eager (
       (2 20)
       (6 60)
       (3 30)
       (8 80)))
     (jit (
       (2 20)
       (6 60)
       (3 30)
       (8 80)))
     (torch (
       (2 20)
       (6 60)
       (3 30)
       (8 80))))
    |}];
  let loss x = apply x |> Value.sum in
  let gradient = eval ~f:(fun () -> grad' ~x:table ~f:loss) |> Value.to_tensor_exn in
  let compiled =
    Staged.unstage (Fox_jit.jit' ~f:(fun x -> grad' ~x ~f:loss) ()) table
    |> Value.to_tensor_exn
  in
  print_s [%message (gradient : Tensor.t) (compiled : Tensor.t)];
  [%expect
    {|
    ((gradient (
       (2 2)
       (3 3)
       (1 1)
       (2 2)))
     (compiled (
       (2 2)
       (3 3)
       (1 1)
       (2 2))))
    |}]
;;

let%expect_test "the base receives the full cotangent and each update receives its slice" =
  let indices = Value.indices [: 2; 0; 2 :] in
  let updates =
    Value.of_tensor (Tensor.of_list2_exn Float [ [ 0.; 1. ]; [ 1.; 2. ]; [ 3.; 4. ] ])
  in
  let loss base ~updates =
    Value.index_add base ~dim:0 ~indices ~updates |> Value.mul table |> Value.sum
  in
  let show x ~f =
    let derivative input = grad' ~x:input ~f in
    let eager = eval ~f:(fun () -> derivative x) |> Value.to_tensor_exn in
    let jit = Staged.unstage (Fox_jit.jit' ~f:derivative ()) x |> Value.to_tensor_exn in
    print_s [%message (eager : Tensor.t) (jit : Tensor.t)]
  in
  show table ~f:(loss ~updates);
  [%expect
    {|
    ((eager (
       (1 10)
       (2 20)
       (3 30)
       (4 40)))
     (jit (
       (1 10)
       (2 20)
       (3 30)
       (4 40))))
    |}];
  show updates ~f:(fun updates -> loss table ~updates);
  [%expect
    {|
    ((eager (
       (3 30)
       (1 10)
       (3 30)))
     (jit (
       (3 30)
       (1 10)
       (3 30))))
    |}]
;;
