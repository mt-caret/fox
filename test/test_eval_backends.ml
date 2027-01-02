open! Core
open! Fox_core
open! Base_quickcheck

module Dims = struct
  type t = int iarray [@@deriving sexp_of, compare]

  (* Bigarray limits the rank of both inputs and intermediate results. *)
  let fits_bigarray dims = Iarray.length dims <= 16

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
    |> Generator.filter ~f:fits_bigarray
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

  let quickcheck_generator_with_dims ~(type_ : Type.Precision.t) ~dims =
    let open Generator.Let_syntax in
    let total_elements = Iarray.fold dims ~init:1 ~f:( * ) in
    let limit =
      match type_ with
      | Float -> 100.
      (* Keep exponentials well within the float32 range. *)
      | Float32 | Bfloat16 -> 2.
    in
    let%map values =
      List.init total_elements ~f:(fun _ -> Generator.float_inclusive (-.limit) limit)
      |> Generator.all
    in
    let tensor =
      match type_ with
      | Float -> Tensor.of_list Float values
      | Bfloat16 -> Tensor.of_list Bfloat16 (List.map values ~f:Bfloat16.of_float)
      | Float32 -> Tensor.of_list Float32 (List.map values ~f:Float32.of_float)
    in
    Tensor.reshape tensor ~dims
  ;;

  let quickcheck_generator =
    let open Generator.Let_syntax in
    let%bind dims = Dims.quickcheck_generator in
    quickcheck_generator_with_dims ~type_:Float ~dims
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
        let shrink tensor ~f =
          Sequence.unfold ~init:tensor ~f:(fun tensor ->
            let tensor' = Tensor.Typed.map (Tensor.Typed.type_ tensor) tensor ~f in
            if Tensor.Typed.allclose ~equal_nan:true tensor tensor'
            then None
            else Some (T tensor', tensor'))
        in
        match Tensor.Typed.type_ tensor with
        | Float -> shrink tensor ~f:(fun x -> x /. 2.)
        | Float32 -> shrink tensor ~f:(fun x -> Float32.div x 2.0s)
        | Bfloat16 ->
          shrink tensor ~f:(fun x -> Bfloat16.of_float (Bfloat16.to_float x /. 2.))
        | Bool | Int64 -> Sequence.empty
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
           | Bfloat16 -> Int.hash_fold_t !hash_state (Bfloat16.to_bits value)
           | Float32 -> Float32.hash_fold_t !hash_state value
           | Int64 -> Int64.hash_fold_t !hash_state value
           | Bool -> Bool.hash_fold_t !hash_state value);
      !hash_state)
  ;;
end

module Dtype = struct
  type t = Type.Packed.t

  let quickcheck_generator = Generator.of_list Type.Packed.all
  let quickcheck_observer = Observer.unmap [%quickcheck.observer: int] ~f:Type.Packed.hash
  let quickcheck_shrinker = Shrinker.atomic
end

module Op = struct
  module Primitive = struct
    include Primitive

    let quickcheck_observer = Observer.unmap [%quickcheck.observer: int] ~f:hash
    let quickcheck_shrinker = Shrinker.atomic
  end

  module Axis = struct
    type t = Mesh.Axis.t

    let quickcheck_generator =
      let mesh = Mesh.create ~axes:[: "single", 1 :] ~devices:[: 0 :] in
      Generator.return (Mesh.axis mesh ~name:"single")
    ;;

    let quickcheck_observer = Observer.unmap [%quickcheck.observer: int] ~f:Mesh.Axis.hash
    let quickcheck_shrinker = Shrinker.atomic
  end

  module Collective = struct
    type t = Op.Collective.t

    let quickcheck_generator =
      let open Op.Collective in
      Generator.of_list
        [ Sum
        ; Mean
        ; All_gather { replay_in_remat = false }
        ; Sum_scatter
        ; Permute [: Some 0 :]
        ; Permute [: None :]
        ; All_to_all { split_axis = 0; concat_axis = -1 }
        ]
    ;;

    let quickcheck_observer =
      Observer.unmap [%quickcheck.observer: int] ~f:Op.Collective.hash
    ;;

    let quickcheck_shrinker = Shrinker.atomic
  end

  module Unary = struct
    type t = Op.Unary.t =
      | Neg
      | Sin
      | Cos
      | Sqrt
      | Exp
      | Log
      | Sigmoid
      | Tanh
      | Erf
      | Round_e4m3fn
      | Round_e5m2
    [@@deriving quickcheck]
  end

  module Binary = struct
    type t = Op.Binary.t =
      | Add
      | Sub
      | Mul
      | Div
      | Maximum
      | Minimum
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
    | Cast of 'value * Dtype.t
    | Axis_index
    | Group_index of Axis.t
    | Grouped of
        { operation : Collective.t
        ; axis : Axis.t
        ; value : 'value
        }
    | Psum of 'value
    | Pmean of 'value
    | All_gather of
        { value : 'value
        ; replicas : int
        } [@quickcheck.do_not_generate]
    | Psum_scatter of
        { value : 'value
        ; replicas : int
        } [@quickcheck.do_not_generate]
    | Fp8_pullback of
        { value : 'value
        ; format : [ `E4m3fn | `E5m2 ]
        ; scale : float
        } [@quickcheck.do_not_generate]
    | Soft_cap of
        { input : 'value
        ; limit : float
        ; part : [ `Value | `Slope ]
        } [@quickcheck.do_not_generate]
    | Online_log_softmax of 'value [@quickcheck.do_not_generate]
    | Ragged_dot of
        { lhs : 'value
        ; rhs : 'value
        ; ids : 'value
        ; groups : int
        ; mode : [ `Matmul | `Matmul_transposed | `Outer_sum ]
        } [@quickcheck.do_not_generate]
    | Custom of
        { primitive : Primitive.t
        ; operands : 'value iarray
        } [@quickcheck.do_not_generate]
    | Quartet_linear of
        { input : 'value
        ; weight : 'value
        ; key : 'value
        ; pass : 'value Operators_intf.Quartet.pass
        } [@quickcheck.do_not_generate]
    | Fused_qkv of
        { qkv : 'value
        ; cos : 'value
        ; sin : 'value
        ; eps : float
        ; query_scale : float
        ; pass : [ `Forward | `Tangent of 'value | `Backward of 'value ]
        } [@quickcheck.do_not_generate]
    | Fused_attention of
        { qkv : 'value
        ; seed : 'value
        ; rate : float
        ; window : int option
        ; pass : [ `Forward | `Tangent of 'value | `Backward of 'value ]
        } [@quickcheck.do_not_generate]
    | Fused_grouped_attention of 'value Operators_intf.Grouped_attention.t
    [@quickcheck.do_not_generate]
    | Fused_layer_norm of
        { input : 'value
        ; weight : 'value
        ; eps : float
        ; kind : Operators_intf.Layer_norm.kind
        ; pass : 'value Operators_intf.Layer_norm.pass
        } [@quickcheck.do_not_generate]
    | Random_bits of
        { key : 'value
        ; dims : int iarray
        } [@quickcheck.do_not_generate]
    | Argsort of
        { value : 'value
        ; dim : int
        ; descending : bool
        }
    | Argmax of
        { value : 'value
        ; dim : int
        ; keep_dims : bool
        }
    | Take_along_axis of
        { value : 'value
        ; dim : int
        ; indices : 'value
        }
    | Scatter_add_along_axis of
        { value : 'value
        ; dim : int
        ; indices : 'value
        ; size : int
        }
    | Select of
        { mask : 'value
        ; on_true : 'value
        ; on_false : 'value
        }
    | Matmul of
        { lhs : 'value
        ; rhs : 'value
        ; precision : [ `Default | `High | `Highest ]
        ; out_type : Dtype.t option
        }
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
    | Max of
        { value : 'value
        ; dims :
            [ `Just of (int Nonempty_list.t[@quickcheck.generator reduce_dims_generator])
            | `All
            ]
        ; keep_dims : bool
        }
    | Min of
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
    | Update_slice of
        { base : 'value
        ; dim : int
        ; start : 'value
        ; update : 'value
        }
    | Concat of
        { values : 'value Nonempty_list.t
        ; dim : int
        }
    | Gather of
        { value : 'value
        ; dim : int
        ; indices : 'value
        }
    | Index_add of
        { base : 'value
        ; dim : int
        ; indices : 'value
        ; updates : 'value
        } [@quickcheck.do_not_generate]
    | Scatter_add of
        { value : 'value
        ; dim : int
        ; indices : 'value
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
  let index_tensor ~dims ~size =
    let%map indices =
      Generator.list_with_length
        ~length:(Iarray.fold dims ~init:1 ~f:( * ))
        (Generator.int_inclusive 0 (size - 1))
    in
    Expr.Atom.Value
      (Tensor.indices (Iarray.of_list indices) |> Tensor.reshape ~dims |> Value.of_tensor)
  in
  Op.quickcheck_generator Generator.unit
  |> generator_filter_bind ~f:(function
    | Axis_index -> return (Some Op.Axis_index)
    | Group_index axis -> return (Some (Op.Group_index axis))
    | (Unary _ | Psum () | Pmean () | Grouped { operation = _; axis = _; value = () }) as
      unary ->
      let make value = Fox_core.Op.map unary ~f:(fun () -> value) in
      let valid_shapes =
        Map.keys values_by_shape
        |> List.filter ~f:(fun shape ->
          Fox_core.Op.infer_shape (make shape) |> Or_error.is_ok)
      in
      (match valid_shapes with
       | [] -> return None
       | shapes ->
         let%map value = choose shapes >>| Map.find_exn values_by_shape >>= choose in
         Some (make value))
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
    | Select { mask = (); on_true = (); on_false = () } ->
      let%bind shape, values = choose (Map.to_alist values_by_shape) in
      let dims = Shape.dims shape in
      let%map mask =
        match Map.find values_by_shape { dims; type_ = T Bool } with
        | Some masks -> choose masks
        | None ->
          let%map bits =
            Generator.list_with_length
              ~length:(Iarray.fold dims ~init:1 ~f:( * ))
              Generator.bool
          in
          Expr.Atom.Value
            (Tensor.of_list Bool bits |> Tensor.reshape ~dims |> Value.of_tensor)
      and on_true = choose values
      and on_false =
        match values with
        | [ _ ] when Type.Packed.is_float (Shape.type_ shape) ->
          let type_ = Type.Packed.float_exn shape.type_ in
          let%map tensor = Tensor.quickcheck_generator_with_dims ~type_ ~dims in
          Expr.Atom.Value (Value.of_tensor tensor)
        | _ -> choose values
      in
      Some (Op.Select { mask; on_true; on_false })
    | Matmul { lhs = (); rhs = (); precision; out_type } ->
      let make lhs rhs = Fox_core.Op.Matmul { lhs; rhs; precision; out_type } in
      let shapes = Map.keys values_by_shape in
      (match
         List.cartesian_product shapes shapes
         |> List.filter ~f:(fun (lhs, rhs) ->
           Fox_core.Op.infer_shape (make lhs rhs) |> Or_error.is_ok)
       with
       | [] -> return None
       | pairs ->
         let%bind lhs, rhs = choose pairs in
         let%map lhs = Map.find_exn values_by_shape lhs |> choose
         and rhs = Map.find_exn values_by_shape rhs |> choose in
         Some (make lhs rhs))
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
    | Slice _ ->
      with_axis (fun ~shape:_ ~value ~dim ~size ->
        let%bind start = Generator.int_inclusive 0 (size - 1) in
        let%map stop = Generator.int_inclusive (start + 1) size in
        Some (Op.Slice { value; dim; start; stop }))
    | Update_slice _ ->
      with_axis (fun ~shape ~value:base ~dim ~size ->
        let axis = Fox_core.Op.normalize_dim shape.dims dim |> ok_exn in
        let%bind width = Generator.int_inclusive 1 size in
        let%map start = index_tensor ~dims:[::] ~size:(size - width + 1) in
        let dims = Iarray.set shape.dims axis width in
        let update =
          Expr.Atom.Value (Tensor.zeros_of_shape { shape with dims } |> Value.of_tensor)
        in
        Some (Op.Update_slice { base; dim; start; update }))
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
    (* These programs take a floating-point input. Exercise random_bits with dynamic Int64
       keys separately in test_numeric_torch. *)
    | All_gather _
    | Psum_scatter _
    | Fp8_pullback _
    | Soft_cap _
    | Online_log_softmax _
    | Fused_qkv _
    | Fused_attention _
    | Fused_grouped_attention _
    | Fused_layer_norm _
    | Ragged_dot _
    | Custom _
    | Quartet_linear _
    | Random_bits _ -> return None
    | Argsort { value = (); dim = _; descending } ->
      with_axis (fun ~shape ~value ~dim ~size:_ ->
        match shape.type_ with
        | T Bool -> return None
        | T (Float | Float32 | Bfloat16 | Int64) ->
          return (Some (Op.Argsort { value; dim; descending })))
    | Cast ((), type_) ->
      let%bind values = choose (Map.data values_by_shape) in
      let%map value = choose values in
      Some (Op.Cast (value, type_))
    | Argmax { value = (); dim = _; keep_dims } ->
      with_axis (fun ~shape ~value ~dim ~size:_ ->
        match shape.type_ with
        | T Bool -> return None
        | T (Float | Float32 | Bfloat16 | Int64) ->
          return (Some (Op.Argmax { value; dim; keep_dims })))
    | Take_along_axis _ ->
      with_axis (fun ~shape ~value ~dim ~size ->
        let%bind length = Generator.int_inclusive 1 4 in
        let axis = Fox_core.Op.normalize_dim shape.dims dim |> ok_exn in
        let%map indices = index_tensor ~dims:(Iarray.set shape.dims axis length) ~size in
        Some (Op.Take_along_axis { value; dim; indices }))
    | Scatter_add_along_axis _ ->
      with_axis (fun ~shape ~value ~dim ~size:_ ->
        match shape.type_ with
        | T Bool | T Int64 -> return None
        | T Float | T Float32 | T Bfloat16 ->
          let%bind size = Generator.int_inclusive 1 4 in
          let%map indices = index_tensor ~dims:shape.dims ~size in
          Some (Op.Scatter_add_along_axis { value; dim; indices; size }))
    | Gather _ ->
      with_axis (fun ~shape:_ ~value ~dim ~size ->
        let%bind length = Generator.int_inclusive 1 4 in
        let%bind dims = choose [ [::]; [: length :]; [: 2; length :] ] in
        let%map indices = index_tensor ~dims ~size in
        Some (Op.Gather { value; dim; indices }))
    (* A dedicated generator below covers permutations and duplicate indices while
       respecting the backend-dependent accumulation order of index_add. *)
    | Index_add _ -> return None
    | Scatter_add _ ->
      (* An index tensor consumes a contiguous span of the update shape. A scalar consumes
         no axes and inserts one, even for a scalar update. *)
      let%bind shape, values = choose (Map.to_alist values_by_shape) in
      (match Shape.type_ shape with
       | T Bool | T Int64 -> return None
       | T Float | T Float32 | T Bfloat16 ->
         let dims = Shape.dims shape in
         let rank = Iarray.length dims in
         let%bind length = Generator.int_inclusive 0 (Int.min rank 2)
         and size = Generator.int_inclusive 1 5 in
         let output_rank = rank - length + 1 in
         let%bind axis = Generator.int_inclusive 0 (output_rank - 1) in
         let%map dim = choose [ axis; axis - output_rank ]
         and value = choose values
         and indices = index_tensor ~dims:(Iarray.sub dims ~pos:axis ~len:length) ~size in
         Some (Op.Scatter_add { value; dim; indices; size }))
    | (Sum _ | Max _ | Min _ | Broadcast _ | Reshape _) as op ->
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

let expr_generator ~(type_ : Type.Precision.t) ~op_nums =
  let open Generator.Let_syntax in
  let%bind dims = Dims.quickcheck_generator in
  let type_ =
    match type_ with
    | Float -> Type.Packed.T Float
    | Float32 -> T Float32
    | Bfloat16 -> T Bfloat16
  in
  let arg : Expr.Var.t = { name = "arg"; shape = { dims; type_ } } in
  let%map _values_by_shape, equations =
    List.range 0 op_nums
    |> List.fold
         ~init:(return (Shape.Map.singleton arg.shape [ Expr.Atom.Var arg ], []))
         ~f:(fun accum i ->
           let%bind values_by_shape, equations = accum in
           let%map op, shape =
             op_generator ~values_by_shape
             |> Generator.filter_map ~f:(fun op ->
               let shape =
                 Fox_core.Op.map op ~f:Expr.Atom.shape |> Fox_core.Op.infer_shape_exn
               in
               Option.some_if (Dims.fits_bigarray shape.dims) (op, shape))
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
    ~out_tree_def:(Value_tree.Def.leaf_of_shape (Expr.Var.shape out))
;;

let%expect_test "expr_generator" =
  let random = Splittable_random.of_int 0 in
  let show op_nums =
    let expr =
      Generator.generate (expr_generator ~type_:Float ~op_nums) ~size:6 ~random
    in
    Expr.to_string_hum expr ~value_to_string:(fun value ->
      [%sexp (Value.shape value : Shape.t)] |> Sexp.to_string)
    |> print_endline
  in
  show 1;
  [%expect
    {|
    arg[4]: float ->
    v_0[1]: float = slice arg dim=0 start=3 stop=4;
    ( v_0 )
    |}];
  show 2;
  [%expect
    {|
    arg[5]: float ->
    v_0[5]: float = update_slice arg dim=-1 start=((dims())(type_ Int64)) update=((dims(4))(type_ Float));
    v_1[5,5]: float = scatter_add arg dim=0 indices=((dims())(type_ Int64)) size=5;
    ( v_1 )
    |}];
  show 3;
  [%expect
    {|
    arg[4,1]: float ->
    v_0[4,1]: float = slice arg dim=1 start=0 stop=1;
    v_1[4,2]: float = concat v_0 arg dim=1;
    v_2[]: int64 = axis_index;
    ( v_2 )
    |}];
  show 4;
  [%expect
    {|
    arg[6]: float ->
    v_0[]: float = max arg dims=all keep_dims=false;
    v_1[4]: float = take_along_axis arg dim=-1 indices=((dims(4))(type_ Int64));
    v_2[]: float = matmul arg arg precision=highest;
    v_3[12]: float = concat arg arg dim=0;
    ( v_3 )
    |}];
  show 5;
  [%expect
    {|
    arg[4]: float ->
    v_0[4]: float = scatter_add_along_axis arg dim=-1 indices=((dims(4))(type_ Int64)) size=4;
    v_1[3]: float = take_along_axis arg dim=0 indices=((dims(3))(type_ Int64));
    v_2[1]: float = slice arg dim=0 start=3 stop=4;
    v_3[3]: float = take_along_axis v_1 dim=-1 indices=((dims(3))(type_ Int64));
    v_4[]: float = matmul v_2 v_2 precision=high;
    ( v_4 )
    |}]
;;

let fun_generator ~type_ ~op_nums =
  let open Generator.Let_syntax in
  let%bind expr = expr_generator ~type_ ~op_nums in
  match Expr.parameters expr with
  | [ var ] ->
    let%map tensor =
      Tensor.quickcheck_generator_with_dims ~type_ ~dims:(Expr.Var.dims var)
    in
    tensor, expr
  | _ -> failwith "fun_generator: expected 1 parameter"
;;

(* Reductions and transcendental functions can differ by a few ULPs across backends.
   Require the same infinities and NaN positions, then compare finite results with both
   absolute and relative tolerances. *)
let tensors_close ?(atol = 1e-8) a b =
  Shape.equal (Tensor.shape a) (Tensor.shape b)
  &&
  match Tensor.type_ a with
  | T (Bool | Int64) -> Tensor.allclose a b
  | T (Bfloat16 | Float32) -> Tensor.allclose ~equal_nan:true a b
  | T Float ->
    let flat t = Tensor.reshape t ~dims:[: Tensor.length t :] in
    let a = flat a
    and b = flat b in
    List.range 0 (Tensor.length a)
    |> List.for_all ~f:(fun i ->
      let x = Tensor.get_exn Float a [: i :] in
      let y = Tensor.get_exn Float b [: i :] in
      Float.(x = y)
      || (Float.is_nan x && Float.is_nan y)
      || (Float.is_finite x
          && Float.is_finite y
          && Float.(abs (x - y) <= atol + (1e-5 * max (abs x) (abs y)))))
;;

let compare_backends ?(atol = 1e-8) input ~f =
  let eager = eval ~f:(fun () -> f input) |> Value.to_tensor_exn in
  let jit = Staged.unstage (Fox_jit.jit' ~f ()) input |> Value.to_tensor_exn in
  let torch = Fox_torch.Pytorch.handle ~f:(fun () -> f input) |> Value.to_tensor_exn in
  if not (tensors_close ~atol eager jit && tensors_close ~atol eager torch)
  then raise_s [%message (eager : Tensor.t) (jit : Tensor.t) (torch : Tensor.t)];
  eager
;;

let check_backends input ~f = compare_backends input ~f |> [%sexp_of: Tensor.t] |> print_s

let test_programs ~type_ ~trials ~gradients =
  List.iter [ 1; 2; 3; 4 ] ~f:(fun op_nums ->
    let programs = fun_generator ~type_ ~op_nums in
    let programs =
      match gradients with
      | false -> programs
      | true ->
        Generator.filter programs ~f:(fun (_, expr) ->
          match
            Expr.return_vals expr |> Nonempty_list.hd |> Expr.Atom.shape |> Shape.type_
          with
          | T Float | T Float32 | T Bfloat16 -> true
          | T Bool | T Int64 -> false)
    in
    Quickcheck.test
      programs
      ~trials
      ~sexp_of:(fun (tensor, expr) ->
        [%sexp
          { op_nums : int
          ; tensor : Tensor.t
          ; expr : string = Expr.to_string_hum expr ~value_to_string:Value.to_string
          }])
      ~f:(fun (tensor, expr) ->
        let f value = eval_expr' expr value in
        let f =
          match gradients with
          | false -> f
          | true -> fun x -> grad' ~x ~f:(fun x -> f x |> Value.sum)
        in
        ignore (compare_backends ~atol:1e-6 (Value.of_tensor tensor) ~f : Tensor.t)))
;;

let%test_unit "random expressions across eager, JIT and Torch" =
  test_programs ~type_:Float ~trials:100 ~gradients:false;
  test_programs ~type_:Float32 ~trials:30 ~gradients:false;
  test_programs ~type_:Bfloat16 ~trials:30 ~gradients:false
;;

let%test_unit "index_add permutations and repeated rows across eager, JIT and Torch" =
  let cases =
    let open Generator.Let_syntax in
    let entries n =
      Generator.list_with_length ~length:n (Generator.float_inclusive (-8.) 8.)
    in
    let%map base = entries 4
    and updates = entries 6
    and indices = Generator.list_with_length ~length:6 (Generator.int_inclusive 0 3)
    and permutation = Generator.list_permutations (List.range 0 4) in
    ~base, ~updates, ~indices, ~permutation
  in
  Quickcheck.test
    cases
    ~trials:20
    ~sexp_of:
      [%sexp_of:
        base:float list * updates:float list * indices:int list * permutation:int list]
    ~f:(fun (~base, ~updates, ~indices, ~permutation) ->
      let check ~base ~indices ~updates =
        let indices = Value.indices (Iarray.of_list indices) in
        let updates = Value.of_tensor updates in
        let f x = Value.index_add x ~dim:0 ~indices ~updates in
        ignore (compare_backends (Value.of_tensor base) ~f : Tensor.t)
      in
      let vector values =
        Tensor.of_list Bfloat16 (List.map values ~f:Bfloat16.of_float)
      in
      (* A permutation admits arbitrary Bfloat16 values. *)
      check
        ~base:(vector base)
        ~indices:permutation
        ~updates:(vector (List.take updates 4));
      (* Six updates into four rows guarantee a repeat. Integer partial sums are bounded
         by 56, exact in any accumulation order at all three precisions. *)
      let as_int x = Float.round_nearest x in
      let base = List.map base ~f:as_int in
      let updates = List.map updates ~f:as_int in
      let single values = Tensor.of_list Float32 (List.map values ~f:Float32.of_float) in
      check ~base:(vector base) ~indices ~updates:(vector updates);
      check ~base:(single base) ~indices ~updates:(single updates);
      check
        ~base:(Tensor.of_list Float base)
        ~indices
        ~updates:(Tensor.of_list Float updates))
;;

let%test_unit "random gradients across eager, JIT and Torch" =
  test_programs ~type_:Float ~trials:100 ~gradients:true;
  test_programs ~type_:Float32 ~trials:30 ~gradients:true;
  test_programs ~type_:Bfloat16 ~trials:30 ~gradients:true
;;

let%expect_test "eval expr vs torch" =
  Quickcheck.test
    (fun_generator ~type_:Float ~op_nums:1)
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

let%expect_test "softmax shifts each slice by its own maximum" =
  let x = Value.of_tensor (Tensor.of_list Float [ 1000.; 0. ]) in
  check_backends x ~f:(Value.softmax ~dim:0);
  [%expect {| (1 0) |}];
  let x =
    Value.of_tensor (Tensor.of_list2_exn Float [ [ 1000.; 0. ]; [ -1000.; -1000. ] ])
  in
  check_backends x ~f:(Value.softmax ~dim:(-1));
  [%expect {| ((1 0) (0.5 0.5)) |}];
  let weights = Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 1. ] ]) in
  check_backends x ~f:(fun x ->
    grad' ~f:(fun x -> Value.sum Value.O.(Value.softmax ~dim:1 x * weights)) ~x);
  [%expect {| ((0 0) (0.5 -0.5)) |}]
;;

let%expect_test "softmax of empty batches and empty reduction axes" =
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ]) in
  let empty_batch x = Value.slice x ~dim:0 ~start:1 ~stop:1 |> Value.softmax ~dim:1 in
  let empty_rows x =
    Value.gather x ~dim:1 ~indices:(Value.indices [::]) |> Value.softmax ~dim:1
  in
  check_backends x ~f:empty_batch;
  [%expect {| ((dims (0 2))) |}];
  check_backends x ~f:empty_rows;
  [%expect {| ((dims (2 0))) |}];
  check_backends x ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (empty_batch x)));
  [%expect {| ((0 0) (0 0)) |}]
;;

let%expect_test "statistics over an empty batch preserve the unreduced axes" =
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2.; 3. ] ]) in
  let batch x = Value.slice x ~dim:0 ~start:1 ~stop:1 in
  check_backends x ~f:(fun x -> Value.scale (batch x) 2.);
  [%expect {| ((dims (0 3))) |}];
  check_backends x ~f:(fun x -> Value.mean (batch x) ~dims:(`Just [ 1 ]));
  [%expect {| ((dims (0))) |}];
  check_backends x ~f:(fun x -> Value.var (batch x) ~dims:(`Just [ -1 ]) ~keep_dims:true);
  [%expect {| ((dims (0 1))) |}];
  let std x = Value.std (batch x) ~dims:(`Just [ -1 ]) ~correction:false in
  check_backends x ~f:std;
  [%expect {| ((dims (0))) |}];
  check_backends x ~f:(fun x -> grad' ~x ~f:(fun x -> Value.sum (std x)));
  [%expect {| ((0 0 0)) |}]
;;

let%test_unit "reducing an empty axis yields NaN" =
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ []; [] ]) in
  let check ~dims ~f =
    let result = compare_backends x ~f in
    [%test_eq: int iarray] (Tensor.dims result) dims;
    Tensor.to_typed_exn Float result
    |> Tensor.Typed.iter ~f:(fun x -> assert (Float.is_nan x))
  in
  check ~dims:[: 2 :] ~f:(fun x -> Value.mean x ~dims:(`Just [ -1 ]));
  check ~dims:[::] ~f:(fun x -> Value.var x);
  check ~dims:[::] ~f:(fun x -> Value.std x ~correction:false)
;;

let%expect_test "select masks, branches and cotangents" =
  let x = Value.of_tensor (Tensor.of_list Float [ 1.; -2.; 3. ]) in
  let positive x = Value.gt x (Value.neg x) in
  check_backends x ~f:(fun x ->
    Value.select ~mask:(positive x) ~on_true:x ~on_false:(Value.neg x));
  [%expect {| (1 2 3) |}];
  check_backends x ~f:(fun x ->
    Value.select
      ~mask:(positive (Value.sum x))
      ~on_true:(positive x)
      ~on_false:(positive (Value.neg x)));
  [%expect {| (true false true) |}];
  check_backends x ~f:(fun x ->
    grad'
      ~f:(fun x -> Value.select ~mask:(positive x) ~on_true:x ~on_false:x |> Value.sum)
      ~x);
  [%expect {| (1 1 1) |}];
  check_backends x ~f:(fun x ->
    grad'
      ~f:(fun x ->
        Value.select ~mask:(positive x) ~on_true:(Value.neg x) ~on_false:x |> Value.sum)
      ~x);
  [%expect {| (-1 1 -1) |}];
  (* An inner derivative can close over a boolean mask from the outer derivative. *)
  let f x =
    let mask = positive x in
    derivative ~x ~f:(fun y -> Value.select ~mask ~on_true:Value.O.(y * y) ~on_false:y)
  in
  check_backends (Value.of_float 2.) ~f:(fun x -> derivative ~f ~x);
  [%expect {| 2 |}]
;;

let%expect_test "extrema share derivatives equally across ties" =
  let mat rows = Value.of_tensor (Tensor.of_list2_exn Float rows) in
  let x = mat [ [ 3.; 3.; -5. ]; [ 3.; -7.; -7. ] ] in
  let threshold = Value.of_float 3. in
  let expand t = Value.broadcast t ~dims:(Value.dims x) in
  check_backends x ~f:(fun x ->
    grad' ~f:(fun x -> Value.maximum x (expand threshold) |> Value.sum) ~x);
  [%expect {| ((0.5 0.5 0) (0.5 0 0)) |}];
  check_backends threshold ~f:(fun t ->
    grad' ~f:(fun t -> Value.minimum x (expand t) |> Value.sum) ~x:t);
  [%expect {| 1.5 |}];
  let f x = Value.max x ~dims:(`Just [ 0; -1 ]) in
  let tangent = mat [ [ 1.; 2.; 3. ]; [ 6.; 5.; 4. ] ] in
  check_backends x ~f:(fun primal ->
    let ~value:_, ~tangent = jvp' ~f ~primal ~tangent in
    tangent);
  [%expect {| 3 |}];
  check_backends x ~f:(fun primal ->
    let _, pullback = vjp' ~f ~primal in
    pullback (Value.of_float 6.));
  [%expect {| ((2 2 0) (2 0 0)) |}];
  check_backends x ~f:(fun primal ->
    let _, pullback = vjp' ~f:(fun x -> Value.min x ~dims:(`Just [ -1 ])) ~primal in
    pullback (Value.of_tensor (Tensor.of_list Float [ 2.; 6. ])));
  [%expect {| ((0 0 2) (0 3 3)) |}]
;;

let%test_unit "averaging tied extrema keeps large finite tangents finite" =
  let x = Value.of_tensor (Tensor.of_list Float [ 1.; 1. ]) in
  let tangent = Value.of_tensor (Tensor.of_list Float [ 1e308; 1e308 ]) in
  let check f expected =
    let actual =
      compare_backends x ~f:(fun primal ->
        let ~value:_, ~tangent = jvp' ~f ~primal ~tangent in
        tangent)
    in
    [%test_result: bool]
      (Tensor.allclose actual (Value.to_tensor_exn expected))
      ~expect:true
  in
  check (fun x -> Value.maximum x x) tangent;
  check (fun x -> Value.min x) (Value.of_float 1e308)
;;

let%expect_test "extrema of empty slices have constant identities" =
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ []; [] ]) in
  check_backends x ~f:(fun x -> Value.min x ~dims:(`Just [ -1 ]) ~keep_dims:true);
  [%expect {| ((INF) (INF)) |}];
  let f x = Value.max x in
  check_backends x ~f;
  [%expect {| -INF |}];
  check_backends x ~f:(fun x -> grad' ~f ~x);
  [%expect {| ((dims (2 0))) |}];
  let check_pullback f =
    check_backends x ~f:(fun primal ->
      let _, pullback = vjp' ~f ~primal in
      pullback x)
  in
  check_pullback (fun x -> Value.maximum x x);
  [%expect {| ((dims (2 0))) |}];
  check_pullback (fun x -> Value.select ~mask:(Value.eq x x) ~on_true:x ~on_false:x);
  [%expect {| ((dims (2 0))) |}]
;;

let%expect_test "extrema propagate NaNs only within the affected slice" =
  let x = Value.of_tensor (Tensor.of_list2_exn Float [ [ 7.; Float.nan ]; [ 2.; 3. ] ]) in
  check_backends x ~f:(fun x -> Value.max ~dims:(`Just [ 1 ]) x);
  [%expect {| (NAN 3) |}];
  check_backends x ~f:(fun x -> Value.min ~dims:(`Just [ 0 ]) ~keep_dims:true x);
  [%expect {| ((2 NAN)) |}];
  check_backends x ~f:(fun x -> Value.maximum x (Value.transpose x));
  [%expect {| ((7 NAN) (NAN 3)) |}];
  check_backends x ~f:(fun x -> Value.minimum x (Value.transpose x));
  [%expect {| ((7 NAN) (NAN 3)) |}]
;;

let%expect_test "indexing and its linearization agree across eager, Torch and XLA" =
  let matrix rows = Value.of_tensor (Tensor.of_list2_exn Float rows) in
  let x = matrix [ [ 1.; 2.; 3. ]; [ 4.; 5.; 6. ] ] in
  let run f = check_backends x ~f in
  let f x =
    Value.concat
      [ Value.slice x ~dim:1 ~start:1 ~stop:2
      ; matrix [ [ 9. ]; [ 8. ] ]
      ; Value.gather x ~dim:(-1) ~indices:(Value.indices [: 2; 0; 2 :])
      ]
      ~dim:(-1)
  in
  run f;
  [%expect {| ((2 9 3 1 3) (5 8 6 4 6)) |}];
  run (fun x ->
    let ~value:_, ~tangent = jvp' ~f ~primal:x ~tangent:(Value.neg x) in
    tangent);
  [%expect {| ((-2 0 -3 -1 -3) (-5 0 -6 -4 -6)) |}];
  run (fun x ->
    let _, pullback = vjp' ~f ~primal:x in
    pullback (matrix [ [ 1.; 2.; 3.; 4.; 5. ]; [ 6.; 7.; 8.; 9.; 10. ] ]));
  [%expect {| ((4 1 8) (9 6 18)) |}];
  run (fun x ->
    let mask = Value.gt x (Value.broadcast (Value.of_float 3.) ~dims:(Value.dims x)) in
    Value.concat
      [ Value.gather mask ~dim:0 ~indices:(Value.indices [: 1; 0 :])
      ; Value.slice mask ~dim:(-2) ~start:1 ~stop:2
      ]
      ~dim:0);
  [%expect {| ((true true true) (false false false) (true true true)) |}];
  let empty x =
    Value.concat
      [ Value.slice x ~dim:1 ~start:3 ~stop:3
      ; Value.gather x ~dim:1 ~indices:(Value.indices [::])
      ]
      ~dim:1
  in
  run empty;
  [%expect {| ((dims (2 0))) |}];
  run (fun x -> grad' ~x ~f:(fun x -> Value.sum (empty x)));
  [%expect {| ((0 0 0) (0 0 0)) |}]
;;

let%expect_test "structural operations preserve Int64 values beyond float precision" =
  let x =
    Tensor.of_list2_exn Int64 [ [ 9007199254740993L; -2L ]; [ 4L; 5L ] ]
    |> Value.of_tensor
  in
  check_backends x ~f:(fun x ->
    let rows = Value.gather x ~dim:0 ~indices:(Value.indices [: 1; 0 :]) in
    let mask =
      Tensor.of_list Bool [ true; false ]
      |> Value.of_tensor
      |> Value.broadcast ~dims:[: 2; 2 :]
    in
    let selected = Value.select ~mask ~on_true:rows ~on_false:(Value.transpose x) in
    let first = Value.slice x ~dim:0 ~start:0 ~stop:1 in
    Value.concat [ selected; first ] ~dim:0
    |> Value.permute ~axes:[: 1; 0 :]
    |> Value.reshape ~dims:[: 1; 6 :]
    |> Value.broadcast ~dims:[: 2; 6 :]);
  [%expect
    {|
    ((4 9007199254740993 9007199254740993 4 5 -2)
     (4 9007199254740993 9007199254740993 4 5 -2))
    |}]
;;

let%expect_test "JIT reads current values of captured index tensors" =
  let indices = ref (Value.indices [: 2; 0 :]) in
  let gather =
    Staged.unstage
      (Fox_jit.jit'
         ~retrace:true
         ~f:(fun x -> Value.gather x ~dim:0 ~indices:!indices)
         ())
  in
  let run () =
    gather (Value.of_tensor (Tensor.of_list Float [ 1.; 2.; 3. ]))
    |> Value.to_tensor_exn
    |> [%sexp_of: Tensor.t]
    |> print_s
  in
  run ();
  [%expect {| (3 1) |}];
  indices := Value.indices [: 1; 1 :];
  run ();
  [%expect {| (2 2) |}]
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

let%expect_test "permutations and their inverses across backends" =
  let x =
    Tensor.Typed.arange 12
    |> Tensor.of_typed
    |> Tensor.reshape ~dims:[: 2; 2; 3 :]
    |> Value.of_tensor
  in
  let check f = check_backends x ~f in
  let permute = Value.permute ~axes:[: 1; 2; 0 :] in
  check permute;
  [%expect {| (((0 6) (1 7) (2 8)) ((3 9) (4 10) (5 11))) |}];
  check Value.transpose;
  [%expect {| (((0 3) (1 4) (2 5)) ((6 9) (7 10) (8 11))) |}];
  check (fun x -> permute Value.O.(x > Value.scale x 0.));
  [%expect
    {|
    (((false true) (true true) (true true))
     ((true true) (true true) (true true)))
    |}];
  check (fun x ->
    grad' ~x ~f:(fun x ->
      let p = permute x in
      Value.sum Value.O.(p * p)));
  [%expect {| (((0 2 4) (6 8 10)) ((12 14 16) (18 20 22))) |}]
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
      let ~value:y, ~tangent:dy =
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
      Tensor.quickcheck_generator_with_dims ~type_:Float ~dims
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
