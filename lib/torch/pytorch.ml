open! Core
open! Fox_core
module Kind = Torch_core.Kind

let uint8 = Kind.(T Uint8)

let of_tensor (tensor : Tensor.t) : Torch.Tensor.t =
  match Tensor.type_ tensor with
  | T Float ->
    Tensor.to_typed_exn Float tensor
    |> Tensor.Private.to_bigarray
    |> Torch.Tensor.of_bigarray
  | T Bfloat16 ->
    Tensor.to_typed_exn Bfloat16 tensor
    |> Tensor.Typed.map Float32 ~f:Bfloat16.to_float32
    |> Tensor.Private.to_float32_bigarray
    |> Torch.Tensor.of_bigarray
    |> Torch.Tensor.to_type ~type_:Kind.(T BFloat16)
  | T Float32 ->
    Tensor.to_typed_exn Float32 tensor
    |> Tensor.Private.to_float32_bigarray
    |> Torch.Tensor.of_bigarray
  | T Int64 ->
    Tensor.to_typed_exn Int64 tensor
    |> Tensor.Private.to_int64_bigarray
    |> Torch.Tensor.of_bigarray
  | T Bool ->
    Tensor.to_typed_exn Bool tensor
    |> Tensor.Private.to_char_bigarray
    |> Torch.Tensor.of_bigarray
;;

let to_tensor (t : Torch.Tensor.t) : Tensor.t =
  let t = Torch.Tensor.to_device t ~device:Cpu in
  let of_uint8_tensor t =
    Torch.Tensor.to_bigarray t ~kind:Bigarray.char
    |> Tensor.Private.of_char_bigarray
    |> Tensor.of_typed
  in
  let open Kind in
  match Torch.Tensor.kind t with
  | T Int64 ->
    Torch.Tensor.to_bigarray t ~kind:Bigarray.int64
    |> Tensor.Private.of_int64_bigarray
    |> Tensor.of_typed
  | T BFloat16 ->
    Torch.Tensor.to_type t ~type_:(T Float)
    |> Torch.Tensor.to_bigarray ~kind:Bigarray.float32
    |> Tensor.Private.of_float32_bigarray
    |> Tensor.Typed.map Bfloat16 ~f:Bfloat16.of_float32
    |> Tensor.of_typed
  | T Double ->
    Torch.Tensor.to_bigarray t ~kind:Bigarray.float64
    |> Tensor.Private.of_float_bigarray
    |> Tensor.of_typed
  | T Float ->
    Torch.Tensor.to_bigarray t ~kind:Bigarray.float32
    |> Tensor.Private.of_float32_bigarray
    |> Tensor.of_typed
  | T Uint8 -> of_uint8_tensor t
  | T Bool -> of_uint8_tensor (Torch.Tensor.to_type t ~type_:uint8)
  | T _ ->
    raise_s
      [%message
        "Pytorch.to_tensor: unsupported torch kind"
          ~shape:(Torch.Tensor.shape t : int list)]
;;

module Primitive = struct
  let backend
    : (device:Torch.Device.t -> Torch.Tensor.t iarray -> Torch.Tensor.t) Type_equal.Id.t
    =
    Type_equal.Id.create ~name:"torch" sexp_of_opaque
  ;;
end

module Eval = struct
  type t = Torch.Tensor.t

  let axis_size () = 1
  let sexp_of_t t = [%sexp_of: int list] (Torch.Tensor.shape t)

  let of_float ~(type_ : Type.Precision.t) f =
    match type_ with
    | Float -> Torch.Tensor.of_double0 f
    | Float32 -> Torch.Tensor.of_float0 f
    | Bfloat16 ->
      Torch.Tensor.of_float0 f |> Torch.Tensor.to_type ~type_:Kind.(T BFloat16)
  ;;

  let indices values = of_tensor (Tensor.indices values)
  let dims t = Torch.Tensor.shape t |> Iarray.of_list

  let shape (t : t) : Shape.t =
    let dims = dims t in
    let open Kind in
    match Torch.Tensor.kind t with
    | T Double -> { dims; type_ = T Float }
    | T Float -> { dims; type_ = T Float32 }
    | T BFloat16 -> { dims; type_ = T Bfloat16 }
    | T Int64 -> { dims; type_ = T Int64 }
    | T Bool | T Uint8 -> { dims; type_ = T Bool }
    | T _ ->
      raise_s
        [%message
          "Pytorch: unsupported torch kind" ~shape:(Iarray.to_list dims : int list)]
  ;;

  let eval_unchecked ~device (op : t Op.t) : t =
    let module Tt = Torch.Tensor in
    (* Torch takes a vector for both index_select and index_add. An empty axis admits only
       an empty vector, so there are no endpoints to clamp to. *)
    let clamped_indices indices ~size =
      let flat = Tt.flatten indices ~start_dim:0 in
      if size = 0
      then flat
      else Tt.clamp flat ~min:(Torch.Scalar.int 0) ~max:(Torch.Scalar.int (size - 1))
    in
    let reduction_axes value = function
      | `All -> List.init (List.length (Tt.shape value)) ~f:Fn.id
      | `Just dims -> Nonempty_list.to_list dims
    in
    (* Torch's amax and amin reject empty slices. Fill them with the same identities as
       the eager and OpenXLA reductions. *)
    let empty_reduction ~like identity integer_identity =
      let out = Op.map op ~f:shape |> Op.infer_shape_exn in
      let scalar =
        match out.type_ with
        | T Int64 -> of_tensor (Tensor.of_lit Int64 integer_identity)
        | T Bool -> invalid_arg "Fox: expected numeric values for an extremum"
        | T (Float | Float32 | Bfloat16) ->
          of_float ~type_:(Type.Packed.float_exn out.type_) identity
      in
      Tt.broadcast_to
        (Tt.to_device scalar ~device:(Tt.device like))
        ~size:(Iarray.to_list out.dims)
    in
    let index_add ~base ~updates ~dim ~indices =
      let out = Op.map op ~f:shape |> Op.infer_shape_exn in
      let index = clamped_indices indices ~size:out.dims.:(dim) in
      let update_dims = Iarray.set out.dims dim (List.hd_exn (Tt.shape index)) in
      let base =
        match base with
        | Some x -> x
        | None ->
          Tt.zeros
            ~kind:(Tt.kind updates)
            ~device:(Tt.device updates)
            (Iarray.to_list out.dims)
      in
      Tt.index_add
        base
        ~dim
        ~index
        ~source:(Tt.reshape updates ~shape:(Iarray.to_list update_dims))
    in
    match op with
    (* There is no input tensor from which to infer the device. *)
    | Axis_index | Group_index _ -> Tt.zeros ~device ~kind:Kind.(T Int64) []
    | Psum x | Pmean x | Grouped { operation = Sum | Mean; axis = _; value = x } -> x
    | Grouped { operation = Permute targets; axis = _; value } ->
      (match targets.:(0) with
       | None -> Tt.zeros_like value
       | Some _ -> value)
    | Grouped { operation = All_gather _ | Sum_scatter | All_to_all _; axis = _; value }
    | All_gather { value; replicas = _ }
    | Psum_scatter { value; replicas = _ } ->
      let out = Op.map op ~f:shape |> Op.infer_shape_exn in
      Tt.reshape value ~shape:(Iarray.to_list out.dims)
    | Fp8_pullback _ -> Operators_intf.Fp8.unsupported ()
    | Soft_cap _ -> invalid_arg "Fox.soft_cap: requires jit"
    | Online_log_softmax _ -> invalid_arg "Fox.online_log_softmax: requires a CUDA jit"
    | Fused_qkv _ -> invalid_arg "Fox.fused_qkv: requires a CUDA jit"
    | Fused_attention _ -> invalid_arg "Fox.fused_attention: requires a CUDA jit"
    | Fused_grouped_attention _ ->
      invalid_arg "Fox.fused_grouped_attention: requires a CUDA jit"
    | Ragged_dot _ -> invalid_arg "Fox.ragged_dot: requires a CUDA jit"
    | Fused_layer_norm { kind; input = _; weight = _; eps = _; pass = _ } ->
      Operators_intf.Layer_norm.requires_cuda kind
    | Custom { primitive; operands } ->
      (* [handle_on_device] enters this interpreter directly. Validate the external
         implementation even when the call bypasses [Op.Make_operators]. *)
      let expected = Op.map op ~f:shape |> Op.infer_shape_exn in
      let result =
        Fox_core.Primitive.find_exn primitive ~backend:Primitive.backend ~device operands
      in
      let actual = shape result in
      if not (Shape.equal expected actual)
      then
        raise_s
          [%message
            "Incorrect Torch primitive result"
              (primitive : Fox_core.Primitive.t)
              (expected : Shape.t)
              (actual : Shape.t)];
      if not (Torch.Device.equal (Tt.device result) device)
      then
        raise_s
          [%message
            "Incorrect Torch primitive result device" (primitive : Fox_core.Primitive.t)];
      result
    | Quartet_linear _ -> invalid_arg "Fox.quartet_linear: use jit on CPU or CUDA"
    | Random_bits { key; dims } ->
      let constant x =
        of_tensor (Tensor.of_lit Int64 x) |> Tt.to_device ~device:(Tt.device key)
      in
      let shift_right_logical x n =
        (* Torch sign-extends right shifts. Discard those high bits. *)
        Tt.bitwise_right_shift_tensor_scalar x (Torch.Scalar.int n)
        |> fun x -> Tt.bitwise_and_tensor x (constant Int64.(-1L lsr n))
      in
      let length = Iarray.fold dims ~init:1 ~f:( * ) in
      let index =
        Tt.arange ~end_:(Torch.Scalar.int length) ~options:(Kind.T Int64, Tt.device key)
        |> Tt.reshape ~shape:(Iarray.to_list dims)
      in
      Private.Splitmix64.sample
        ~constant
        ~add:(fun x y -> Tt.add x y)
        ~mul:Tt.mul
        ~logxor:Tt.bitwise_xor_tensor
        ~shift_right_logical
        ~key
        ~index
    | Argsort { value; dim; descending } ->
      Tt.argsort_stable value ~stable:true ~dim ~descending
    | Cast (value, target) ->
      let type_ =
        match target with
        | T Float -> Kind.T Double
        | T Float32 -> Kind.T Float
        | T Bfloat16 -> Kind.T BFloat16
        | T Bool -> Kind.T Bool
        | T Int64 -> Kind.T Int64
      in
      let source = (shape value).type_ in
      if Type.Packed.equal target (T Int64) && Type.Packed.is_float source
      then (
        (* Convert only finite, representable inputs. Apply the exact Int64 endpoints
           after conversion, leaving NaN mapped to zero. Both bounds are exact powers of
           two, so Float32 bounds stay exact and avoid Float64 on MPS. *)
        let bound =
          match Type.Packed.float_exn source with
          | Float -> Tt.of_double0
          | Float32 | Bfloat16 -> Tt.of_float0
        in
        let low = Tt.le_tensor value (bound (-0x1p63)) in
        let high = Tt.ge_tensor value (bound 0x1p63) in
        let invalid = Tt.logical_or (Tt.isnan value) (Tt.logical_or low high) in
        let safe = Tt.where_self ~condition:invalid (Tt.zeros_like value) value in
        let fill x =
          of_tensor (Tensor.of_lit Int64 x) |> Tt.to_device ~device:(Tt.device value)
        in
        Tt.where_self
          ~condition:high
          (fill Int64.max_value)
          (Tt.where_self ~condition:low (fill Int64.min_value) (Tt.to_type safe ~type_)))
      else Tt.to_type value ~type_
    | Argmax { value; dim; keep_dims } -> Tt.argmax value ~dim ~keepdim:keep_dims
    | Take_along_axis { value; dim; indices } ->
      let index =
        clamped_indices indices ~size:(dims value).:(dim)
        |> Tt.reshape ~shape:(Tt.shape indices)
      in
      Tt.gather value ~dim ~index ~sparse_grad:false
    | Scatter_add_along_axis { value; dim; indices; size } ->
      let index = clamped_indices indices ~size |> Tt.reshape ~shape:(Tt.shape indices) in
      let out = Iarray.set (dims indices) dim size in
      Tt.scatter_add
        (Tt.zeros ~kind:(Tt.kind value) ~device:(Tt.device value) (Iarray.to_list out))
        ~dim
        ~index
        ~src:value
    | Unary (kind, a) ->
      (match kind with
       | Neg -> Tt.neg a
       | Sin -> Tt.sin a
       | Cos -> Tt.cos a
       | Sqrt -> Tt.sqrt a
       | Exp -> Tt.exp a
       | Log -> Tt.log a
       | Sigmoid -> Tt.sigmoid a
       | Tanh -> Tt.tanh a
       | Erf -> Tt.erf a
       | Round_e4m3fn ->
         Tt.clamp a ~min:(Torch.Scalar.int (-448)) ~max:(Torch.Scalar.int 448)
         |> Tt.to_type ~type_:Kind.(T Float8_e4m3fn)
         |> Tt.to_type ~type_:Kind.(T Float)
       | Round_e5m2 ->
         Tt.clamp a ~min:(Torch.Scalar.int (-57_344)) ~max:(Torch.Scalar.int 57_344)
         |> Tt.to_type ~type_:Kind.(T Float8_e5m2)
         |> Tt.to_type ~type_:Kind.(T Float))
    | Binary (kind, a, b) ->
      (match kind with
       | Add -> Tt.add a b
       | Sub -> Tt.sub a b
       | Mul -> Tt.mul a b
       | Div -> Tt.div a b
       | Maximum -> Tt.max_other a b
       | Minimum -> Tt.min_other a b
       | Eq -> Tt.eq_tensor a b
       | Gt -> Tt.gt_tensor a b
       | Lt -> Tt.lt_tensor a b)
    | Select { mask; on_true; on_false } ->
      Tt.where_self ~condition:(Tt.to_type mask ~type_:Kind.(T Bool)) on_true on_false
    | Matmul { lhs; rhs; precision = _; out_type } ->
      let wide_product () =
        let promote t = Tt.to_type t ~type_:Kind.(T Float) in
        Tt.matmul (promote lhs) (promote rhs)
      in
      (match Type.Packed.matmul_result_exn ~input:(shape lhs).type_ ~out_type with
       | `Native -> Tt.matmul lhs rhs
       | `Bfloat16 -> Tt.to_type (wide_product ()) ~type_:Kind.(T BFloat16)
       | `Bfloat16_to_float32 -> wide_product ())
    | Transpose a -> Tt.transpose a ~dim0:(-2) ~dim1:(-1)
    | Permute { value; axes } -> Tt.permute value ~dims:(Iarray.to_list axes)
    | Sum { value; dims; keep_dims } ->
      let dim = reduction_axes value dims in
      Tt.sum_dim_intlist value ~dim:(Some dim) ~keepdim:keep_dims ~dtype:(Tt.kind value)
    | Max { value; dims; keep_dims } ->
      if List.mem (Tt.shape value) 0 ~equal:Int.equal
      then empty_reduction ~like:value Float.neg_infinity Int64.min_value
      else Tt.amax value ~dim:(reduction_axes value dims) ~keepdim:keep_dims
    | Min { value; dims; keep_dims } ->
      if List.mem (Tt.shape value) 0 ~equal:Int.equal
      then empty_reduction ~like:value Float.infinity Int64.max_value
      else Tt.amin value ~dim:(reduction_axes value dims) ~keepdim:keep_dims
    | Broadcast { value; dims } -> Tt.broadcast_to value ~size:(Iarray.to_list dims)
    | Reshape { value; dims } -> Tt.reshape value ~shape:(Iarray.to_list dims)
    | Slice { value; dim; start; stop } ->
      Tt.narrow value ~dim ~start ~length:(stop - start)
    | Concat { values; dim } -> Tt.cat (Nonempty_list.to_list values) ~dim
    | Update_slice { base; dim; start; update } ->
      let out = Op.map op ~f:shape |> Op.infer_shape_exn in
      let width = (dims update).:(dim) in
      let start = clamped_indices start ~size:(out.dims.:(dim) - width + 1) in
      let offsets =
        Tt.arange ~end_:(Torch.Scalar.int width) ~options:(Kind.T Int64, Tt.device base)
      in
      (* A Boolean input is Uint8, while comparisons produce torch.bool. index_copy
         requires identical physical dtypes, even for these two Boolean representations. *)
      let source = Tt.to_type update ~type_:(Tt.kind base) in
      Tt.index_copy base ~dim ~index:(Tt.add start offsets) ~source
    | Gather { value; dim; indices } ->
      let out = Op.map op ~f:shape |> Op.infer_shape_exn in
      let index = clamped_indices indices ~size:(dims value).:(dim) in
      Tt.index_select value ~dim ~index |> Tt.reshape ~shape:(Iarray.to_list out.dims)
    | Scatter_add { value; dim; indices; size = _ } ->
      index_add ~base:None ~updates:value ~dim ~indices
    | Index_add { base; updates; dim; indices } ->
      index_add ~base:(Some base) ~updates ~dim ~indices
  ;;

  let eval_on_device ~device op =
    Option.iter (Op.index_bound op ~dims) ~f:(fun (indices, size) ->
      Tensor.check_indices_exn (to_tensor indices) ~size);
    eval_unchecked ~device op
  ;;

  let eval = eval_on_device ~device:Cpu
end

module Backend = struct
  type t = Torch.Tensor.t

  include Op.Make_operators (Eval)
end

module For_testing = struct
  let eval_unchecked = Eval.eval_unchecked ~device:Cpu
end

let handle ~f =
  Fox_core.eval_with ~f ~handle:(fun op ->
    Op.map op ~f:(fun value -> Value.to_tensor_exn value |> of_tensor)
    |> Op.eval (module Backend)
    |> to_tensor
    |> Value.of_tensor)
;;

module Storage = struct
  type t = { tensor : Torch.Tensor.t @@ global }

  let backend =
    Value.Private.Backend.create
      ~shape:(fun t -> Eval.shape t.tensor)
      ~download:(fun t -> to_tensor t.tensor)
  ;;

  let wrap tensor = Value.Private.of_buffer backend { tensor }

  let tensor ~device value =
    match Value.Private.buffer backend value with
    | None -> Value.to_tensor_exn value |> of_tensor |> Torch.Tensor.to_device ~device
    | Some { tensor } ->
      if not (Torch.Device.equal (Torch.Tensor.device tensor) device)
      then invalid_arg "Fox Torch: tensor belongs to a different device";
      tensor
  ;;
end

let device_put ~device value = Storage.tensor ~device value |> Storage.wrap

let device value =
  Option.map (Value.Private.buffer Storage.backend value) ~f:(fun t ->
    Torch.Tensor.device t.tensor)
;;

let handle_on_device ~device ~f =
  Fox_effect.handle ~f ~handle:(fun op ->
    Op.map op ~f:(Storage.tensor ~device) |> Eval.eval_on_device ~device |> Storage.wrap)
;;
