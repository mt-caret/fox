open! Core
open! Fox_core
open! Base_quickcheck

module Dims = struct
  type t = int iarray [@@deriving sexp_of, compare]

  (* The generator builds a valid (positive, exactly-multiplying) dims array and freezes
     it; the observer and shrinker defer to the [int array] instances. *)
  let quickcheck_generator =
    Generator.fixed_point (fun quickcheck_generator ->
      let open Generator.Let_syntax in
      let%bind total_elements = Generator.size in
      match total_elements with
      | 0 -> return [||]
      | _ ->
        let%bind this_dim = Generator.int_inclusive 1 total_elements in
        (match total_elements / this_dim with
         | 0 | 1 -> return [| this_dim |]
         | remaining_size ->
           let%map dims = Generator.with_size quickcheck_generator ~size:remaining_size in
           Array.append dims [| this_dim |]))
    |> Generator.map ~f:Iarray.of_array
  ;;

  let quickcheck_observer =
    Observer.unmap [%quickcheck.observer: int array] ~f:Iarray.to_array
  ;;

  let quickcheck_shrinker =
    Shrinker.map
      [%quickcheck.shrinker: int array]
      ~f:Iarray.of_array
      ~f_inverse:Iarray.to_array
  ;;
end

module Tensor = struct
  include Tensor

  let quickcheck_generator_with_dims ~dims =
    let open Generator.Let_syntax in
    let total_elements = Iarray.fold dims ~init:1 ~f:( * ) in
    let%map values =
      List.init total_elements ~f:(fun _ -> Generator.float_inclusive (-100.) 100.)
      |> Generator.all
    in
    Tensor.of_list Float values |> Tensor.reshape ~dims
  ;;

  let quickcheck_generator =
    let open Generator.Let_syntax in
    let%bind dims = Dims.quickcheck_generator in
    quickcheck_generator_with_dims ~dims
  ;;

  let quickcheck_shrinker =
    Shrinker.create (fun (Tensor.T tensor) ->
      let dims = Tensor.Typed.dims tensor in
      let sliced_tensors =
        if Iarray.length dims > 0
        then
          Sequence.init dims.:(0) ~f:(fun i ->
            T (Tensor.Typed.left_slice tensor ~indices:[: i :]))
        else Sequence.empty
      in
      let smaller_tensors =
        match Tensor.Typed.type_ tensor with
        | Float ->
          Sequence.unfold ~init:tensor ~f:(fun tensor ->
            let tensor' = Tensor.Typed.map Float tensor ~f:(fun x -> x /. 2.) in
            if Tensor.Typed.allclose ~equal_nan:true tensor tensor'
            then None
            else Some (T tensor', tensor'))
        | Bool ->
          (* TODO: consider shrinking bool tensors *)
          Sequence.empty
      in
      Sequence.interleave (Sequence.of_list [ sliced_tensors; smaller_tensors ]))
  ;;

  let quickcheck_observer =
    Observer.of_hash_fold (fun hash_state (T tensor) ->
      let hash_state = ref hash_state in
      Tensor.Typed.iter tensor ~f:(fun value ->
        hash_state
        := match Tensor.Typed.type_ tensor with
           | Float -> Float.hash_fold_t !hash_state value
           | Bool -> Bool.hash_fold_t !hash_state value);
      !hash_state)
  ;;
end

module Op = struct
  module Unary = struct
    type t = Op.Unary.t =
      | Neg
      | Sin
      | Cos
      | Sqrt
      | Exp
      | Log
      | Sigmoid
    [@@deriving quickcheck]
  end

  module Binary = struct
    type t = Op.Binary.t =
      | Add
      | Sub
      | Mul
      | Div
      | Eq
      | Gt
      | Lt
    [@@deriving quickcheck]
  end

  let reduce_dims_generator =
    [%quickcheck.generator: int Nonempty_list.t]
    |> Generator.filter ~f:(fun dims ->
      [%equal: int list]
        (Nonempty_list.to_list dims |> List.stable_dedup ~compare:Int.compare)
        (Nonempty_list.to_list dims))
  ;;

  type 'value t = 'value Op.t =
    | Unary of Unary.t * 'value
    | Binary of Binary.t * 'value * 'value
    | Matmul of 'value * 'value
    | Transpose of 'value
    | Permute of
        { value : 'value
        ; axes : Dims.t
        }
    | Sum of
        { value : 'value
        ; dims :
            [ `Just of (int Nonempty_list.t[@quickcheck.generator reduce_dims_generator])
            | `All
            ]
        ; keep_dims : bool
        }
    | Broadcast of
        { value : 'value
        ; dims : Dims.t
        }
    | Reshape of
        { value : 'value
        ; dims : Dims.t
        }
    | Slice of
        { value : 'value
        ; dim : int
        ; start : int
        ; stop : int
        }
    | Concat of
        { values : 'value Nonempty_list.t
        ; dim : int
        }
    | Gather of
        { value : 'value
        ; dim : int
        ; indices : Dims.t
        }
    | Scatter_add of
        { value : 'value
        ; dim : int
        ; indices : Dims.t
        ; size : int
        }
  [@@deriving quickcheck]
end

let choose elements =
  assert (not (List.is_empty elements));
  let open Generator.Let_syntax in
  let length = List.length elements in
  let%map index = Generator.int_inclusive 0 (length - 1) in
  List.nth_exn elements index
;;

let generator_filter_bind generator ~f =
  let rec loop ~size ~random =
    let x = Generator.generate generator ~size ~random in
    match Generator.generate (f x) ~size ~random with
    | Some y -> y
    | None -> loop ~size:(size + 1) ~random
  in
  Generator.create loop
;;

let op_generator ~values_by_shape =
  let open Generator.Let_syntax in
  let with_axis f =
    match
      Map.keys values_by_shape
      |> List.filter ~f:(fun shape -> not (Iarray.is_empty (Shape.dims shape)))
    with
    | [] -> return None
    | shapes ->
      let%bind shape = choose shapes in
      let dims = Shape.dims shape in
      let rank = Iarray.length dims in
      let%bind axis = Generator.int_inclusive 0 (rank - 1)
      and value = choose (Map.find_exn values_by_shape shape) in
      let%bind dim = choose [ axis; axis - rank ] in
      f ~shape ~value ~dim ~size:dims.:(axis)
  in
  let index_vector ~length ~size =
    List.init length ~f:(fun _ -> Generator.int_inclusive 0 (size - 1))
    |> Generator.all
    |> Generator.map ~f:Iarray.of_list
  in
  Op.quickcheck_generator Generator.unit
  |> generator_filter_bind ~f:(function
    | Unary (kind, ()) ->
      let valid_shapes =
        Map.keys values_by_shape
        |> List.filter ~f:(fun shape ->
          Fox_core.Op.infer_shape (Op.Unary (kind, shape)) |> Or_error.is_ok)
      in
      let%map value = choose valid_shapes >>| Map.find_exn values_by_shape >>= choose in
      Some (Op.Unary (kind, value))
    | Binary (kind, (), ()) ->
      let valid_shapes =
        Map.keys values_by_shape
        |> List.filter ~f:(fun shape ->
          Fox_core.Op.infer_shape (Op.Binary (kind, shape, shape)) |> Or_error.is_ok)
      in
      let%bind values = choose valid_shapes >>| Map.find_exn values_by_shape in
      let%map value1 = choose values
      and value2 = choose values in
      Some (Op.Binary (kind, value1, value2))
    | Matmul ((), ()) ->
      let shapes = Map.keys values_by_shape in
      (match
         List.cartesian_product shapes shapes
         |> List.filter ~f:(fun (lhs, rhs) ->
           Fox_core.Op.infer_shape (Matmul (lhs, rhs)) |> Or_error.is_ok)
       with
       | [] -> return None
       | pairs ->
         let%bind lhs, rhs = choose pairs in
         let%map lhs = Map.find_exn values_by_shape lhs |> choose
         and rhs = Map.find_exn values_by_shape rhs |> choose in
         Some (Op.Matmul (lhs, rhs)))
    | Transpose () ->
      (match
         Map.keys values_by_shape
         |> List.filter ~f:(fun shape -> Iarray.length (Shape.dims shape) >= 2)
       with
       | [] -> return None
       | all_dims ->
         let%map value = choose all_dims >>| Map.find_exn values_by_shape >>= choose in
         Some (Op.Transpose value))
    | Permute { value = (); axes = _ } ->
      let%bind shape = choose (Map.keys values_by_shape) in
      let%map value = choose (Map.find_exn values_by_shape shape)
      and axes =
        Generator.list_permutations (List.range 0 (Iarray.length (Shape.dims shape)))
      in
      Some (Op.Permute { value; axes = Iarray.of_list axes })
    | Sum { value = (); dims; keep_dims } ->
      (* Filter to operand shapes for which the sum is actually valid - this rejects bool
         shapes (sum is float-only) and, for [`Just], out-of-bounds reduction dims. *)
      let valid_shapes =
        Map.keys values_by_shape
        |> List.filter ~f:(fun shape ->
          Fox_core.Op.infer_shape (Op.Sum { value = shape; dims; keep_dims })
          |> Or_error.is_ok)
      in
      (match valid_shapes with
       | [] -> return None
       | valid_shapes ->
         let%map value =
           choose valid_shapes >>| Map.find_exn values_by_shape >>= choose
         in
         Some (Op.Sum { value; dims; keep_dims }))
    | Slice _ ->
      with_axis (fun ~shape:_ ~value ~dim ~size ->
        let%bind start = Generator.int_inclusive 0 (size - 1) in
        let%map stop = Generator.int_inclusive (start + 1) size in
        Some (Op.Slice { value; dim; start; stop }))
    | Concat _ ->
      with_axis (fun ~shape ~value ~dim ~size:_ ->
        let compatible =
          Map.keys values_by_shape
          |> List.filter ~f:(fun other ->
            Fox_core.Op.infer_shape (Concat { values = [ shape; other ]; dim })
            |> Or_error.is_ok)
        in
        let%map other = choose compatible >>| Map.find_exn values_by_shape >>= choose in
        Some (Op.Concat { values = [ value; other ]; dim }))
    | Gather _ ->
      with_axis (fun ~shape:_ ~value ~dim ~size ->
        let%bind length = Generator.int_inclusive 1 5 in
        let%map indices = index_vector ~length ~size in
        Some (Op.Gather { value; dim; indices }))
    | Scatter_add _ ->
      with_axis (fun ~shape ~value ~dim ~size:length ->
        match Shape.type_ shape with
        | T Bool -> return None
        | T Float ->
          let%bind size = Generator.int_inclusive 1 5 in
          let%map indices = index_vector ~length ~size in
          Some (Op.Scatter_add { value; dim; indices; size }))
    | (Broadcast { value = (); dims = _ } | Reshape { value = (); dims = _ }) as op ->
      (match
         Map.keys values_by_shape
         |> List.filter ~f:(fun input_shape ->
           Fox_core.Op.map op ~f:(fun () -> input_shape)
           |> Fox_core.Op.infer_shape
           |> Or_error.is_ok)
       with
       | [] -> return None
       | all_dims ->
         let%map value = choose all_dims >>| Map.find_exn values_by_shape >>= choose in
         Some (Fox_core.Op.map op ~f:(fun () -> value))))
;;

let expr_generator ~op_nums =
  let open Generator.Let_syntax in
  let%bind dims = Dims.quickcheck_generator in
  let arg : Expr.Var.t = { name = "arg"; shape = { dims; type_ = T Float } } in
  let%map _values_by_shape, equations =
    List.range 0 op_nums
    |> List.fold
         ~init:
           (return
              (Shape.Map.singleton { dims; type_ = T Float } [ Expr.Atom.Var arg ], []))
         ~f:(fun accum i ->
           let%bind values_by_shape, equations = accum in
           let%map op = op_generator ~values_by_shape in
           let shape =
             Fox_core.Op.map op ~f:Expr.Atom.shape |> Fox_core.Op.infer_shape_exn
           in
           let var : Expr.Var.t = { name = [%string "v_%{i#Int}"]; shape } in
           ( Map.add_multi values_by_shape ~key:shape ~data:(Expr.Atom.Var var)
           , { Expr.Eq.var; op } :: equations ))
  in
  let out = List.hd_exn equations |> Expr.Eq.var in
  Expr.create
    ~parameters:[ arg ]
    ~consts:Expr.Var.Map.empty
    ~equations:(List.rev equations)
    ~return_vals:[ Expr.Atom.Var out ]
    ~out_tree_def:(Value_tree.Def.leaf ~dims:(Expr.Var.dims out))
;;

let%expect_test "expr_generator" =
  let random = Splittable_random.of_int 0 in
  for i = 1 to 5 do
    let expr = Generator.generate (expr_generator ~op_nums:i) ~size:6 ~random in
    Expr.to_string_hum expr ~value_to_string:Value.to_string |> print_endline;
    print_endline "--------------------------------"
  done;
  [%expect
    {|
    arg[4]: float ->
    v_0[3]: float = gather arg dim=0 indices=[0, 2, 3];
    ( v_0 )
    --------------------------------
    arg[2,1,1,3]: float ->
    v_0[2,1,5,3]: float = scatter_add arg dim=2 indices=[3] size=5;
    v_1[2,1,1,3]: float = exp arg;
    ( v_1 )
    --------------------------------
    arg[3,1,1,1,2]: float ->
    v_0[3,1,1,1,2]: float = permute arg axes=[0, 3, 1, 2, 4];
    v_1[3,2,1]: float = reshape arg dims=[3, 2, 1];
    v_2[1,2,1]: float = slice v_1 dim=0 start=0 stop=1;
    ( v_2 )
    --------------------------------
    arg[6]: float ->
    v_0[3]: float = slice arg dim=0 start=3 stop=6;
    v_1[4]: float = scatter_add arg dim=0 indices=[3, 2, 0, 1, 2, 3] size=4;
    v_2[]: float = matmul arg arg;
    v_3[10]: float = concat v_1 arg dim=-1;
    ( v_3 )
    --------------------------------
    arg[6]: float ->
    v_0[4]: float = gather arg dim=0 indices=[0, 5, 4, 2];
    v_1[4]: float = exp v_0;
    v_2[6]: bool = lt arg arg;
    v_3[6]: float = broadcast arg dims=[6];
    v_4[2]: float = gather v_1 dim=-1 indices=[2, 1];
    ( v_4 )
    --------------------------------
    |}]
;;

let fun_generator ~op_nums =
  let open Generator.Let_syntax in
  let%bind expr = expr_generator ~op_nums in
  match Expr.parameters expr with
  | [ var ] ->
    let%map tensor = Tensor.quickcheck_generator_with_dims ~dims:(Expr.Var.dims var) in
    tensor, expr
  | _ -> failwith "fun_generator: expected 1 parameter"
;;

(* The eager and XLA backends accumulate reductions in different orders, so
   large-magnitude results (e.g. [sum (exp x)]) legitimately differ by a few ULPs.
   [Tensor.allclose] uses [Float.robustly_compare], an *absolute* 1e-7 tolerance, which
   those differences blow past once values are large. Compare with a relative tolerance
   instead. [Tensor.allclose] still handles bool tensors, nan (via [equal_nan]), and
   matching infinities. *)
let agree a b =
  Tensor.allclose ~equal_nan:true a b
  ||
  match Tensor.type_ a, Tensor.type_ b with
  | T Float, T Float when [%equal: int iarray] (Tensor.dims a) (Tensor.dims b) ->
    let flat t = Tensor.reshape t ~dims:[: Tensor.length t :] in
    let a = flat a
    and b = flat b in
    List.for_all
      (List.init (Tensor.length a) ~f:Fn.id)
      ~f:(fun i ->
        let x = Tensor.get_exn Float a [: i :] in
        let y = Tensor.get_exn Float b [: i :] in
        Float.( <= ) (Float.abs (x -. y)) (1e-6 +. (1e-5 *. Float.abs y)))
  | _, _ -> false
;;

let%expect_test "eval expr vs xla" =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  (* Multi-op programs (not just single ops) exercise compositions across both backends. *)
  List.iter [ 1; 2; 3; 4 ] ~f:(fun op_nums ->
    Quickcheck.test
      (fun_generator ~op_nums)
      ~trials:100
      ~sexp_of:(fun (tensor, expr) ->
        [%sexp
          { op_nums : int
          ; tensor : Tensor.t
          ; expr : string = Expr.to_string_hum expr ~value_to_string:Value.to_string
          }])
      ~f:(fun (tensor, expr) ->
        let f value = eval_expr' expr value in
        let value = Value.of_tensor tensor in
        let eval_result = eval ~f:(fun () -> f value) in
        let xla_result = Staged.unstage (Fox_jit.jit' ~f ()) value in
        assert (agree (Value.to_tensor_exn eval_result) (Value.to_tensor_exn xla_result))))
;;

(* torch's transcendental ops (exp/sin/...) and its reductions differ from OCaml's libm
   and sequential reductions by a few ULPs. The eager backend's [Tensor.allclose] uses
   [Float.robustly_compare], whose tolerance is absolute (~1e-7), so at large magnitudes
   it demands near-bit-exactness and rejects those ULP-level differences. Compare with a
   relative tolerance instead (NaNs and infinities still must match exactly). *)
let tensors_close a b =
  [%equal: int iarray] (Tensor.dims a) (Tensor.dims b)
  &&
  match Tensor.type_ a, Tensor.type_ b with
  | T Bool, T Bool -> Tensor.allclose a b
  | T Float, T Float ->
    let n = Tensor.length a in
    let a = Tensor.reshape a ~dims:[: n :] in
    let b = Tensor.reshape b ~dims:[: n :] in
    List.range 0 n
    |> List.for_all ~f:(fun i ->
      let x = Tensor.get_exn Float a [: i :] in
      let y = Tensor.get_exn Float b [: i :] in
      Float.equal x y
      || (Float.is_nan x && Float.is_nan y)
      || Float.( <= )
           (Float.abs (x -. y))
           (1e-8 +. (1e-5 *. Float.max (Float.abs x) (Float.abs y))))
  | _, _ -> false
;;

let%expect_test "eval expr vs torch" =
  Quickcheck.test
    (fun_generator ~op_nums:1)
    ~trials:300
    ~sexp_of:(fun (tensor, expr) ->
      [%sexp
        { tensor : Tensor.t
        ; expr : string = Expr.to_string_hum expr ~value_to_string:Value.to_string
        }])
    ~f:(fun (tensor, expr) ->
      let f value = eval_expr' expr value in
      let value = Value.of_tensor tensor in
      let eval_result = eval ~f:(fun () -> f value) in
      let torch_result = Fox_torch.Pytorch.handle ~f:(fun () -> f value) in
      assert (
        tensors_close (Value.to_tensor_exn eval_result) (Value.to_tensor_exn torch_result)))
;;

(* A deterministic check that [Bool] tensors round-trip through the torch backend: a
   comparison produces a [Bool] which is then fed back into [eq]/[reshape]/[broadcast]
   (exercising [Pytorch.of_tensor]'s bool path, i.e. fox-bool -> torch), and the result is
   compared against the eager backend. [v > -v] is true exactly where [v] is positive. *)
let%expect_test "torch backend round-trips bool intermediates" =
  let input = Tensor.of_list2_exn Float [ [ 1.; -2. ]; [ 3.; -4. ] ] in
  let run f =
    let value = Value.of_tensor input in
    let eager = eval ~f:(fun () -> f value) |> Value.to_tensor_exn in
    let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f value) |> Value.to_tensor_exn in
    assert (tensors_close eager torch);
    print_s [%sexp (eager : Tensor.t)]
  in
  let positive value = Value.O.(value > Value.neg value) in
  run (fun v -> Value.O.(positive v = positive v));
  [%expect {| ((true true) (true true)) |}];
  run (fun v -> positive v |> Value.reshape ~dims:[: 4 :]);
  [%expect {| (true false true false) |}];
  run (fun v -> positive v |> Value.broadcast ~dims:[: 1; 2; 2 :]);
  [%expect {| (((true false) (true false))) |}]
;;

(* A deterministic check over the structurally non-trivial ops (matmul, transpose, and the
   reductions with [`Just]/negative dims/[keep_dims]) so coverage of these does not rely
   on quickcheck's random op draws. Each result is also cross-checked against the eager
   backend. *)
let%expect_test "torch backend matches eager on fixed matmul/transpose/sum" =
  let a = Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  let run f =
    let value = Value.of_tensor a in
    let eager = eval ~f:(fun () -> f value) |> Value.to_tensor_exn in
    let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f value) |> Value.to_tensor_exn in
    assert (tensors_close eager torch);
    print_s [%sexp (eager : Tensor.t)]
  in
  run (fun v -> Value.matmul v (Value.transpose v));
  [%expect {| ((5 11) (11 25)) |}];
  run (fun v -> Value.sum v ~dims:(`Just [ 0 ]) ~keep_dims:false);
  [%expect {| (4 6) |}];
  run (fun v -> Value.sum v ~dims:(`Just [ -1 ]) ~keep_dims:true);
  [%expect {| ((3) (7)) |}];
  run (fun v -> Value.mean v ~keep_dims:false);
  [%expect {| 2.5 |}]
;;

let%expect_test "indexing and its linearization agree across eager, Torch and XLA" =
  let matrix rows = Value.of_tensor (Tensor.of_list2_exn Float rows) in
  let x = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let run f =
    let eager = eval ~f:(fun () -> f x) |> Value.to_tensor_exn in
    let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f x) |> Value.to_tensor_exn in
    let jit = Staged.unstage (Fox_jit.jit' ~f ()) x |> Value.to_tensor_exn in
    assert (tensors_close eager torch);
    assert (tensors_close eager jit);
    print_s [%sexp (eager : Tensor.t)]
  in
  let f x =
    Value.concat
      [ Value.slice x ~dim:1 ~start:1 ~stop:2
      ; matrix [ [ 9. ]; [ 8. ] ]
      ; Value.gather x ~dim:(-1) ~indices:[: 2; 0; 2 :]
      ]
      ~dim:(-1)
  in
  run f;
  [%expect {| ((2 9 3 1 3) (5 8 6 4 6)) |}];
  run (fun x -> jvp' ~f ~primal:x ~tangent:(Value.neg x) |> snd);
  [%expect {| ((-2 0 -3 -1 -3) (-5 0 -6 -4 -6)) |}];
  run (fun x ->
    let _, pullback = vjp' ~f ~primal:x in
    pullback (matrix [ [ 1.; 2.; 3.; 4.; 5. ]; [ 6.; 7.; 8.; 9.; 10. ] ]));
  [%expect {| ((4 1 8) (9 6 18)) |}];
  run (fun x ->
    let mask = Value.gt x (Value.broadcast (Value.of_float 3.) ~dims:(Value.dims x)) in
    Value.concat
      [ Value.gather mask ~dim:0 ~indices:[: 1; 0 :]
      ; Value.slice mask ~dim:(-2) ~start:1 ~stop:2
      ]
      ~dim:0);
  [%expect {| ((true true true) (false false false) (true true true)) |}];
  let empty x =
    Value.concat
      [ Value.slice x ~dim:1 ~start:3 ~stop:3; Value.gather x ~dim:1 ~indices:[::] ]
      ~dim:1
  in
  run empty;
  [%expect {| ((dims (2 0))) |}];
  run (fun x -> grad' ~x ~f:(fun x -> Value.sum (empty x)));
  [%expect {| ((0 0 0) (0 0 0)) |}]
;;

let%expect_test "JIT distinguishes static gather indices of equal length" =
  let indices = ref [: 2; 0 :] in
  let gather =
    Staged.unstage (Fox_jit.jit' ~f:(fun x -> Value.gather x ~dim:0 ~indices:!indices) ())
  in
  let run () =
    gather (Value.of_tensor (Tensor.of_list Float [ 1.; 2.; 3. ]))
    |> Value.to_tensor_exn
    |> [%sexp_of: Tensor.t]
    |> print_s
  in
  run ();
  indices := [: 1; 1 :];
  run ();
  [%expect {|
    (3 1)
    (2 2)
    |}]
;;

let%expect_test "grad+jit vs grad+eval" =
  let test ~f ~x =
    eval ~f:(fun () -> f x) |> [%sexp_of: Value.t] |> print_s;
    Staged.unstage (Fox_jit.jit' ~f ()) x |> [%sexp_of: Value.t] |> print_s
  in
  test
    ~f:(fun value -> grad' ~f:(fun value -> Value.O.(value * value)) ~x:value)
    ~x:(Value.of_float 1.);
  [%expect {|
    (Tensor 2 Float)
    (Tensor 2 Float)
    |}];
  test
    ~f:(fun value ->
      grad' ~f:(fun value -> Value.O.(value / value) |> Value.sum) ~x:value)
    ~x:(Value.of_tensor (Tensor.of_list Float [ 1.; 1. ]));
  [%expect
    {|
    (Tensor (0 0) (dims (2)) (type_ Float))
    (Tensor (0 0) (dims (2)) (type_ Float))
    |}];
  test
    ~f:(fun value -> grad' ~f:(fun value -> Value.sqrt value |> Value.sum) ~x:value)
    ~x:(Value.of_tensor (Tensor.of_list Float [ 1.; 1. ]));
  [%expect
    {|
    (Tensor (0.5 0.5) (dims (2)) (type_ Float))
    (Tensor (0.5 0.5) (dims (2)) (type_ Float))
    |}]
;;

let%expect_test "eval grad expr vs xla" =
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  List.iter [ 1; 2; 3; 4 ] ~f:(fun op_nums ->
    Quickcheck.test
      (fun_generator ~op_nums)
      ~trials:100
      ~sexp_of:(fun (tensor, expr) ->
        [%sexp
          { op_nums : int
          ; tensor : Tensor.t
          ; expr : string = Expr.to_string_hum expr ~value_to_string:Value.to_string
          }])
      ~f:(fun (tensor, expr) ->
        let f value =
          grad'
            ~f:(fun value ->
              let expr_result = eval_expr' expr value in
              let expr_result_shape = Value.shape expr_result in
              match Shape.type_ expr_result_shape with
              | T Float -> Value.sum expr_result
              | T Bool ->
                (* TODO: somehow prevent return type from being a boolean? *)
                (* We can't really differentiate bool tensors, so we just sum the input
                   instead. *)
                Value.sum value)
            ~x:value
        in
        let value = Value.of_tensor tensor in
        let eval_result = eval ~f:(fun () -> f value) in
        let xla_result = Staged.unstage (Fox_jit.jit' ~f ()) value in
        assert (agree (Value.to_tensor_exn eval_result) (Value.to_tensor_exn xla_result))))
;;

let%expect_test "permutations and their inverses across backends" =
  let x =
    Tensor.Typed.arange 12
    |> Tensor.of_typed
    |> Tensor.reshape ~dims:[: 2; 2; 3 :]
    |> Value.of_tensor
  in
  let check f =
    let eager = eval ~f:(fun () -> f x) |> Value.to_tensor_exn in
    let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f x) |> Value.to_tensor_exn in
    let jit = Staged.unstage (Fox_jit.jit' ~f ()) x |> Value.to_tensor_exn in
    assert (tensors_close eager torch && tensors_close eager jit);
    print_s [%sexp (eager : Tensor.t)]
  in
  let permute = Value.permute ~axes:[: 1; 2; 0 :] in
  check permute;
  check Value.transpose;
  check (fun x -> permute Value.O.(x > Value.scale x 0.));
  check (fun x ->
    grad' ~x ~f:(fun x ->
      let p = permute x in
      Value.sum Value.O.(p * p)));
  [%expect
    {|
    (((0 6) (1 7) (2 8)) ((3 9) (4 10) (5 11)))
    (((0 3) (1 4) (2 5)) ((6 9) (7 10) (8 11)))
    (((false true) (true true) (true true))
     ((true true) (true true) (true true)))
    (((0 2 4) (6 8 10)) ((12 14 16) (18 20 22)))
    |}]
;;

let%expect_test "matmul broadcasts different batch axes on each side" =
  let operand dims values =
    Tensor.of_list Float values |> Tensor.reshape ~dims |> Value.of_tensor
  in
  let a = operand [: 2; 1; 1; 2 :] [ 1.; 2.; 3.; 4. ] in
  let b = operand [: 1; 2; 2; 1 :] [ 5.; 6.; 7.; 8. ] in
  let ones x = Tensor.Typed.ones ~dims:(Value.dims x) |> Value.of_typed_tensor in
  let f (a, b) = Value.matmul a b in
  let y, dy, (da, db) =
    eval ~f:(fun () ->
      let y, dy =
        jvp
          (module Value.Tuple2)
          (module Value)
          ~f
          ~primals:(a, b)
          ~tangents:(ones a, ones b)
      in
      let _, pullback = vjp (module Value.Tuple2) (module Value) ~f ~primals:(a, b) in
      y, dy, pullback (ones y))
  in
  print_s [%message (y : Value.t) (dy : Value.t) (da : Value.t) (db : Value.t)];
  [%expect
    {|
    ((y
      (Tensor ((((17)) ((23))) (((39)) ((53)))) (dims (2 2 1 1)) (type_ Float)))
     (dy
      (Tensor ((((14)) ((18))) (((18)) ((22)))) (dims (2 2 1 1)) (type_ Float)))
     (da (Tensor ((((12 14))) (((12 14)))) (dims (2 1 1 2)) (type_ Float)))
     (db (Tensor ((((4) (6)) ((4) (6)))) (dims (1 2 2 1)) (type_ Float))))
    |}]
;;

let%expect_test "matmul and both gradients across eager, XLA and Torch" =
  let inputs =
    let open Generator.Let_syntax in
    let dim = Generator.int_inclusive 1 4 in
    let%bind p = dim
    and q = dim
    and m = dim
    and k = dim
    and n = dim in
    let operand rows cols =
      let%bind dims =
        choose
          [ [: k :]
          ; [: rows; cols :]
          ; [: q; rows; cols :]
          ; [: p; 1; rows; cols :]
          ; [: 1; q; rows; cols :]
          ; [: p; q; rows; cols :]
          ]
      in
      Tensor.quickcheck_generator_with_dims ~dims
    in
    let%map lhs = operand m k
    and rhs = operand k n in
    lhs, rhs
  in
  let module Out = Treeable.Tuple2 (Value) (Value.Tuple2) in
  let f primals =
    let y, pullback =
      vjp
        (module Value.Tuple2)
        (module Value)
        ~f:(fun (a, b) -> Value.matmul a b)
        ~primals
    in
    y, pullback y
  in
  let jit = Staged.unstage (Fox_jit.jit (module Value.Tuple2) (module Out) ~f ()) in
  let values outputs =
    Out.tree_of_t outputs |> Value_tree.flatten |> List.map ~f:Value.to_tensor_exn
  in
  Quickcheck.test
    inputs
    ~trials:32
    ~sexp_of:[%sexp_of: Tensor.With_shape.t * Tensor.With_shape.t]
    ~f:(fun (lhs, rhs) ->
      let x = Value.of_tensor lhs, Value.of_tensor rhs in
      let eager = eval ~f:(fun () -> f x) |> values in
      let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f x) |> values in
      List.iter2_exn eager torch ~f:(fun a b -> assert (tensors_close a b));
      List.iter2_exn eager (jit x |> values) ~f:(fun a b -> assert (tensors_close a b)))
;;
