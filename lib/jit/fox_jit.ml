open! Core
open! Ox_kernel
open! Fox_core
module Transfers = Runtime.Transfers

let device_put = Runtime.device_put
let is_device = Runtime.is_device
let blit_to_tensor = Runtime.blit_to_tensor
let block_until_ready = Runtime.block_until_ready
let release = Runtime.release

let constant builder (Tensor.T tensor) =
  match Tensor.Typed.type_ tensor with
  | Float -> Openxla.Op.constant builder (Tensor.Private.to_bigarray tensor)
  | Bfloat16 ->
    Openxla.Op.constant_bf16_bits builder (Tensor.Private.to_bfloat16_bigarray tensor)
  | Float32 -> Openxla.Op.constant builder (Tensor.Private.to_float32_bigarray tensor)
  | Bool -> Openxla.Op.constant builder (Tensor.Private.to_char_bigarray tensor)
  | Int64 -> Openxla.Op.constant builder (Tensor.Private.to_int64_bigarray tensor)
;;

let element_type type_ : Openxla.Element_type.t =
  match (type_ : Type.Packed.t) with
  | T Float -> F64
  | T Float32 -> F32
  | T Bfloat16 -> BF16
  | T Bool -> Pred
  | T Int64 -> S64
;;

let parameter builder ~index ~name shape =
  let xla_shape =
    Openxla.Shape.create_iarray (element_type (Shape.type_ shape)) (Shape.dims shape)
  in
  Openxla.Op.parameter builder ~index ~name xla_shape, shape
;;

(* A binary operation such as [x * x] reads a single buffer element twice. This counts as
   one use for donation. Primitive lowerings need the actual operand count. *)
let donation_source (op : _ Expr.Atom.t Op.t) =
  match op with
  | Index_add { base; dim = _; indices = _; updates = _ }
  | Update_slice { base; dim = _; start = _; update = _ } -> `Base base
  | Binary (_, (Var x as lhs), Var y) when Expr.Var.equal x y -> `Elementwise [ lhs ]
  | Unary _ | Binary _ | Select _ -> `Elementwise (Op.to_list op)
  | Argsort _
  | Axis_index
  | Group_index _
  | Grouped _
  | Psum _
  | Pmean _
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
  | Random_bits _
  | Cast _
  | Argmax _
  | Take_along_axis _
  | Scatter_add_along_axis _
  | Matmul _
  | Transpose _
  | Permute _
  | Sum _
  | Max _
  | Min _
  | Broadcast _
  | Reshape _
  | Slice _
  | Concat _
  | Gather _
  | Scatter_add _ -> `None
;;

let count_uses (expr : _ Expr.t) ~operands =
  let uses = Hashtbl.create (module Expr.Var) in
  let count = function
    | Expr.Atom.Var var -> Hashtbl.incr uses var
    | Value _ -> ()
  in
  List.iter expr.equations ~f:(fun { op; _ } -> List.iter (operands op) ~f:count);
  List.iter expr.regions ~f:(fun r -> List.iter r.operands ~f:count);
  Nonempty_list.iter expr.return_vals ~f:count;
  uses
;;

(* Forward a possible input buffer along shape-preserving elementwise operations.
   Requiring one consumer per step prevents two outputs claiming the same buffer and
   avoids forcing copies when another branch still needs the original data. *)
let infer_aliases ~donate_captures (expr : _ Expr.t) =
  let uses =
    count_uses expr ~operands:(fun op ->
      match donation_source op with
      | `Elementwise inputs -> inputs
      | `Base _ | `None -> Op.to_list op)
  in
  let outputs = Nonempty_list.to_list expr.return_vals in
  let donors = Hashtbl.create (module Expr.Var) in
  let offer var parameter =
    match Hashtbl.find uses var with
    | Some 1 -> Hashtbl.set donors ~key:var ~data:parameter
    | _ -> ()
  in
  (* Cached captures must remain live for the next call. Only per-call uploads can give
     their buffers to a result. *)
  let candidates =
    if donate_captures then expr.parameters @ Map.keys expr.consts else expr.parameters
  in
  List.iteri candidates ~f:(fun parameter var ->
    let dims = Expr.Var.dims var in
    if not (Iarray.is_empty dims || Iarray.mem dims 0 ~equal:Int.equal)
    then offer var parameter);
  List.iter expr.equations ~f:(fun { var; op } ->
    match donation_source op with
    | `Base (Var input) -> Option.iter (Hashtbl.find donors input) ~f:(offer var)
    | `Base (Value _) | `None -> ()
    | `Elementwise inputs ->
      List.find_map inputs ~f:(function
        | Expr.Atom.Var input when Shape.equal input.shape var.shape ->
          Hashtbl.find donors input
        | Var _ | Value _ -> None)
      |> Option.iter ~f:(offer var));
  List.filter_mapi outputs ~f:(fun output -> function
    | Value _ -> None
    | Var var ->
      Option.map (Hashtbl.find donors var) ~f:(fun parameter ->
        { Openxla.Computation.parameter; output }))
;;

(* The same IDs may occur in a gather and its transpose. Check them once against the
   smallest axis size, including on cache hits. *)
let gather_index_bounds ~replicas (expr : Value.t Expr.t) =
  (* Argsort and argmax produce indices into their input axis. Even a one-element slice
     can contain any index from that original range. *)
  let limits = Hashtbl.create (module Expr.Var) in
  let add bounds indices size =
    match (indices : Value.t Expr.Atom.t) with
    | Var var ->
      (match Hashtbl.find limits var with
       | Some limit when limit <= size -> bounds
       | Some _ | None ->
         Map.update bounds var ~f:(function
           | None -> size
           | Some n -> Int.min size n))
    | Value value ->
      Tensor.check_indices_exn (Value.to_tensor_exn value) ~size;
      bounds
  in
  List.fold expr.equations ~init:Expr.Var.Map.empty ~f:(fun bounds { op; var } ->
    let record limit = Hashtbl.set limits ~key:var ~data:limit in
    (match op with
     | Axis_index -> record replicas
     | Group_index axis -> record (Mesh.Axis.size axis)
     | Argsort { value; dim; descending = _ } | Argmax { value; dim; keep_dims = _ } ->
       let dims = Expr.Atom.dims value in
       let axis = Op.normalize_dim dims dim |> ok_exn in
       record dims.:(axis)
     | Slice { value; dim = _; start = _; stop = _ } | Reshape { value; dims = _ } ->
       (match value with
        | Var source -> Option.iter (Hashtbl.find limits source) ~f:record
        | Value _ -> ())
     (* Unknown producers have no proven range. [Op.index_bound] still checks each use. *)
     | _ -> ());
    match Op.index_bound op ~dims:Expr.Atom.dims with
    | Some (indices, size) -> add bounds indices size
    | None -> bounds)
;;

(* Only unconditional checks in this expression can be discharged on the host. Nested
   regions return validity only for the path they executed. *)
module Bounds = struct
  type t =
    { here : int Expr.Var.Map.t
    ; nested : bool
    }

  let empty = { here = Expr.Var.Map.empty; nested = false }
  let is_empty t = (not t.nested) && Map.is_empty t.here
end

let rec index_bounds ~replicas ~check_indices (expr : Value.t Expr.t) =
  if not check_indices
  then Bounds.empty
  else (
    let checked body =
      not (Bounds.is_empty (index_bounds ~replicas ~check_indices body))
    in
    let nested =
      List.exists expr.regions ~f:(fun region ->
        match region.body with
        | Cond { on_true; on_false; inputs = _ } -> checked on_true || checked on_false
        | Scan { steps; body; reverse = _; carry = _; items = _ } ->
          steps > 0 && checked body)
    in
    { Bounds.here = gather_index_bounds ~replicas expr; nested })
;;

let index_vector (indices, shape) =
  let dims = Shape.dims shape in
  let length = Iarray.fold dims ~init:1 ~f:( * ) in
  let vector =
    match Iarray.length dims with
    | 1 -> indices
    | _ -> Openxla.Op.reshape_iarray indices [: length :]
  in
  vector, length
;;

let index_limit builder ~dims n =
  Openxla.Op.broadcast_in_dim_iarray
    (Openxla.Op.scalar_s64 builder (I64.of_int n))
    ~dims
    ~axes:[::]
;;

let clamp_indices builder ~dims ~size indices =
  let bound = index_limit builder ~dims in
  Openxla.Op.max (bound 0) indices |> Openxla.Op.min (bound (size - 1))
;;

(* Validate the original indices separately from the numerical operations. All checks for
   device-computed indices share one extra scalar output. *)
let indices_valid ~builder ~env bounds =
  let module X = Openxla.Op in
  Map.to_alist bounds
  |> List.map ~f:(fun (var, size) ->
    let ids, length = index_vector (Map.find_exn env var) in
    let limit = index_limit builder ~dims:[: length :] in
    X.bit_and (X.ge ids (limit 0)) (X.lt ids (limit size))
    |> X.reduce_all_iarray ~axes:[: 0 :])
  |> List.reduce ~f:X.bit_and
;;

let iota builder ~dims ~axis =
  Openxla.Op.iota builder ~axis (Openxla.Shape.create_iarray S64 dims)
;;

(* Scatter row numbers to invert the permutation. When every destination is written
   exactly once, XLA can fuse the resulting gather with its consumer. *)
let restore_rows builder ~length ~order ~least updates =
  let module X = Openxla.Op in
  let dims = [: length :] in
  let inverse =
    X.index_add
      (index_limit builder ~dims 0)
      ~axis:0
      ~indices:order
      ~updates:(iota builder ~dims ~axis:0)
  in
  let restored = X.index_select updates ~axis:0 ~indices:inverse in
  (* CUDA scatter atomically adds each value to positive zero. This clears -0 and flushes
     subnormal updates in the Float32 accumulator used for F32 and BF16. A literal
     addition to zero gets removed by XLA. *)
  X.select
    ~mask:(X.lt (X.abs restored) least)
    ~on_true:(X.zeros_like restored)
    ~on_false:restored
;;

let random_bits builder ~key ~dims =
  let module X = Openxla.Op in
  let fill x = X.broadcast_in_dim_iarray x ~dims ~axes:[::] in
  let constant x = fill (X.scalar_s64 builder (I64.unbox x)) in
  (* Reshape a single counter so the random stream follows row-major order. *)
  let length = Iarray.fold dims ~init:1 ~f:( * ) in
  let index = X.reshape_iarray (iota builder ~axis:0 ~dims:[: length :]) dims in
  let shift_right_logical x n =
    (* The adapter has signed integer division and no shift instruction. Shift the low 63
       bits with a positive divisor and put the sign bit back. *)
    let low = X.bit_and x (constant Int64.max_value) in
    let high = X.convert (X.lt x (constant 0L)) S64 in
    X.add
      (X.div low (constant Int64.(1L lsl n)))
      (X.mul high (constant (Int64.shift_left 1L (63 - n))))
  in
  Private.Splitmix64.sample
    ~constant
    ~add:X.add
    ~mul:X.mul
    ~logxor:X.bit_xor
    ~shift_right_logical
    ~key:(fill key)
    ~index
;;

(* Clamp before adding strides, so an invalid index cannot reach an adjacent row. *)
let along_axis_offsets builder ~dims ~dim (indices, shape) =
  let module X = Openxla.Op in
  let dim = Op.normalize_dim dims dim |> ok_exn in
  let output = Shape.dims shape in
  if Iarray.mem output 0 ~equal:Int.equal
  then X.reshape_iarray indices [: 0 :]
  else (
    let fill = index_limit builder ~dims:output in
    let clamped = clamp_indices builder ~dims:output ~size:dims.:(dim) indices in
    let offset =
      Iarray.foldi dims ~init:None ~f:(fun axis acc n ->
        if n = 1
        then acc
        else (
          let i = if axis = dim then clamped else iota builder ~dims:output ~axis in
          match acc with
          | None -> Some i
          | Some prev -> Some (X.add (X.mul prev (fill n)) i)))
      |> Option.value ~default:clamped
    in
    fst (index_vector (offset, shape)))
;;

let scatter_add_along_axis builder ~dims ~dim ~indices ~size ~zero value =
  let module X = Openxla.Op in
  let dim = Op.normalize_dim dims dim |> ok_exn in
  let ids, shape = indices in
  let input = Shape.dims shape in
  if size > 0 && input.:(dim) = 1
  then (
    (* With one update per slice no writes can collide. A select can fuse into subsequent
       operations, avoiding the dense zero buffer in sparse losses. *)
    let clamped = clamp_indices builder ~dims:input ~size ids in
    let axes = Iarray.init (Iarray.length dims) ~f:Fn.id in
    let expand x = X.broadcast_in_dim_iarray x ~dims ~axes in
    let mask = X.eq (iota builder ~dims ~axis:dim) (expand clamped) in
    (* The initial positive zero matters when a masked gradient is negative zero. *)
    let initial = X.broadcast_in_dim_iarray zero ~dims:input ~axes:[::] in
    let updates = fst value in
    let updates =
      X.select ~mask:(X.eq updates initial) ~on_true:initial ~on_false:updates
    in
    X.select
      ~mask
      ~on_true:(expand updates)
      ~on_false:(X.broadcast_in_dim_iarray zero ~dims ~axes:[::]))
  else (
    let offsets = along_axis_offsets builder ~dims ~dim indices in
    let updates, _ = index_vector value in
    let length = Iarray.fold dims ~init:1 ~f:( * ) in
    let zeros = X.broadcast_in_dim_iarray zero ~dims:[: length :] ~axes:[::] in
    X.reshape_iarray (X.index_add zeros ~axis:0 ~indices:offsets ~updates) dims)
;;

(* x c / hypot(x,c). A single ratio in [0,1] suffices for both the output and its slope.
   In particular, squaring a large finite Bfloat16 input before dividing would spuriously
   turn the result into zero or NaN. *)
let soft_cap builder ~dims ~limit ~part value =
  let module X = Openxla.Op in
  let constant x =
    X.scalar_f32 builder (F32.of_f64 (F64.unbox x))
    |> X.broadcast_in_dim_iarray ~dims ~axes:[::]
  in
  let x = X.convert value F32 in
  let magnitude = X.abs x in
  let limit = constant limit in
  let larger = X.gt magnitude limit in
  let select on_true on_false = X.select ~mask:larger ~on_true ~on_false in
  let ratio = X.div (select limit magnitude) (select magnitude limit) in
  let one = constant 1. in
  let denominator = X.sqrt (X.add one (X.mul ratio ratio)) in
  match part with
  | `Value ->
    let signed =
      X.select ~mask:(X.lt x (constant 0.)) ~on_true:(X.neg limit) ~on_false:limit
    in
    X.convert (X.div (select signed x) denominator) BF16
  | `Slope ->
    let scale = X.div (select ratio one) denominator in
    X.mul (X.mul scale scale) scale
;;

(* Avoid feeding NaNs or out-of-range values into a backend float-to-int conversion. The
   upper bound is exclusive since 2^63 - 1 rounds to 2^63 as a float. *)
let saturated_int64 builder value shape =
  let module X = Openxla.Op in
  let expand x = X.broadcast_in_dim_iarray x ~dims:(Shape.dims shape) ~axes:[::] in
  let float x =
    X.convert (X.scalar_f64 builder (F64.unbox x)) (element_type (Shape.type_ shape))
    |> expand
  in
  let int x = expand (X.scalar_s64 builder (I64.unbox x)) in
  let low = X.le value (float (-0x1p63)) in
  let high = X.ge value (float 0x1p63) in
  let invalid = X.bit_or (X.ne value value) (X.bit_or low high) in
  let safe = X.select ~mask:invalid ~on_true:(float 0.) ~on_false:value in
  let result =
    X.select ~mask:low ~on_true:(int Int64.min_value) ~on_false:(X.convert safe S64)
  in
  X.select ~mask:high ~on_true:(int Int64.max_value) ~on_false:result
;;

let xla_argmax builder (value, shape) ~dim ~keep_dims =
  let module X = Openxla.Op in
  let dims = Shape.dims shape in
  let axes = [: dim :] in
  let expand t =
    X.broadcast_in_dim_iarray t ~dims ~axes:(Iarray.init (Iarray.length dims) ~f:Fn.id)
  in
  let peak = X.reduce_max_iarray value ~axes ~keep_dims:true |> expand in
  let maxima = X.eq value peak in
  let mask =
    if Type.Packed.is_float (Shape.type_ shape)
    then (
      (* A NaN anywhere on the axis takes precedence over finite maxima. *)
      let nan = X.ne value value in
      let any_nan = X.reduce_any_iarray nan ~axes ~keep_dims:true |> expand in
      X.select ~mask:any_nan ~on_true:nan ~on_false:maxima)
    else maxima
  in
  let sentinel =
    X.scalar_s64 builder (I64.of_int dims.:(dim))
    |> X.broadcast_in_dim_iarray ~dims ~axes:[::]
  in
  X.select ~mask ~on_true:(iota builder ~dims ~axis:dim) ~on_false:sentinel
  |> X.reduce_min_iarray ~axes ~keep_dims
;;

module Primitive = struct
  type target =
    [ `Cpu
    | `Cuda of Openxla.Client.Cuda_capability.t option Lazy.t
    ]

  type context =
    { builder : Openxla.Builder.t
    ; operands : Openxla.Op.t iarray
    ; shape : Shape.t
    ; target : target
    ; unique_producer : int -> Fox_core.Primitive.t option
    ; random_bits : key:Openxla.Op.t -> dims:int iarray -> Openxla.Op.t
    ; check_capacity : overflow:Openxla.Op.t -> unit
    }

  let backend : (context -> Openxla.Op.t) Type_equal.Id.t =
    Type_equal.Id.create ~name:"jit" sexp_of_opaque
  ;;

  (* Use the same program as the lowering. Captures are parameters in a child program, so
     they can never inherit the caller's producer. *)
  let unique_producer (expr : _ Expr.t) =
    let producers =
      lazy
        (let uses = count_uses expr ~operands:Op.to_list in
         List.filter_map expr.equations ~f:(fun { var; op } ->
           match Hashtbl.find uses var with
           | Some 1 ->
             Option.map (Op.as_custom op) ~f:(fun (~primitive, ~operands:_) ->
               var, primitive)
           | Some _ | None -> None)
         |> Expr.Var.Map.of_alist_exn)
    in
    fun source i ->
      let ~primitive:_, ~operands = Option.value_exn (Op.as_custom source) in
      match operands.:(i) with
      | Expr.Atom.Value _ -> None
      | Var input -> Map.find (Lazy.force producers) input
  ;;

  let lower primitive ~builder ~operands ~shape ~target ~unique_producer ~check_capacity =
    let lower = Fox_core.Primitive.find_exn primitive ~backend in
    let result =
      lower
        { builder
        ; operands
        ; shape
        ; target
        ; unique_producer
        ; random_bits = random_bits builder
        ; check_capacity
        }
    in
    let actual = Openxla.Op.shape result in
    if not
         (Openxla.Element_type.equal
            (Openxla.Shape.element_type actual)
            (element_type shape.type_)
          && [%equal: int iarray] (Openxla.Shape.dims_iarray actual) shape.dims)
    then
      raise_s
        [%message
          "Incorrect JIT primitive result"
            (primitive : Fox_core.Primitive.t)
            ~expected:(shape : Shape.t)
            ~actual:(Openxla.Shape.to_string actual : string)];
    result
  ;;
end

type target =
  { device : Primitive.target
  ; quartet : Quartet_linear.kernels option Lazy.t
  ; report : (kernel:string -> Sexp.t -> unit) option
  }

let cuda_target ~print_hlo ~capability =
  let report =
    if print_hlo
    then
      Some
        (fun ~kernel decision ->
          eprint_s
            [%message
              "Fox_jit.lower"
                (kernel : string)
                ~capability:
                  (Lazy.force capability : Openxla.Client.Cuda_capability.t option)
                (decision : Sexp.t)])
    else None
  in
  let quartet = lazy (Some (Quartet_linear.select (Lazy.force capability))) in
  { device = `Cuda capability; quartet; report }
;;

let target ~print_hlo = function
  | Some client when String.Caseless.equal (Openxla.Client.platform_name client) "cuda" ->
    (* Share the capability query across Quartet conversion and optional loss diagnostics.
       Other computations do not need to query the devices. *)
    cuda_target ~print_hlo ~capability:(lazy (Openxla.Client.cuda_capability client))
  | Some _ | None -> { device = `Cpu; quartet = lazy None; report = None }
;;

let fused_attention qkv ~seed ~rate ~window ~pass =
  let module A = Openxla.Op.Cudnn_attention in
  let dropout = Option.some_if Float.(rate > 0.) (~rate, ~seed) in
  let call = A.forward ?window ?dropout qkv in
  match pass with
  | `Forward -> A.output call
  | `Tangent _ ->
    invalid_arg
      "Fox.fused_attention: use unfused attention for forward-mode differentiation"
  | `Backward (cotangent, _) ->
    (* XLA shares the forward call and its statistics with the primal unless a checkpoint
       explicitly requests a new evaluation. *)
    A.backward call ~cotangent
;;

let fused_grouped_attention op ~time ~checks =
  let module A = Openxla.Op.Cudnn_attention in
  let open Operators_intf.Grouped_attention in
  let { inputs = { query; key; value }; documents; window; pass } = map op ~f:fst in
  let segments =
    Option.map documents ~f:(fun { starts; slots_per_row } ->
      let segments = A.Segments.create ~slots_per_row starts in
      if slots_per_row < time
      then
        checks
        := Device_check.capacity ~overflow:(A.Segments.overflow segments) :: !checks;
      segments)
  in
  let state = A.Separate.forward ?segments ?window ~query ~key ~value () in
  match pass with
  | Forward -> A.Separate.output state
  | Tangent _ ->
    invalid_arg "Fox.fused_grouped_attention: use unfused attention for forward mode"
  | Backward { cotangent; wrt } ->
    let ~query, ~key, ~value = A.Separate.backward state ~cotangent in
    (match wrt with
     | `Query -> query
     | `Key -> key
     | `Value -> value)
;;

let control_parameter builder ~index shape =
  fst (parameter builder ~index ~name:("arg" ^ Int.to_string index) shape)
;;

let rec contains_collective (expr : Value.t Expr.t) =
  List.exists expr.equations ~f:(fun eq -> Op.is_collective eq.op)
  || List.exists expr.regions ~f:(fun region ->
    match region.body with
    | Scan { steps; body; reverse = _; carry = _; items = _ } ->
      steps > 0 && contains_collective body
    | Cond { inputs = _; on_true; on_false } ->
      contains_collective on_true || contains_collective on_false)
;;

let rec lower
  ~target
  ~replicas
  (expr : Value.t Expr.t)
  arguments
  ~const_ops
  ~builder
  ~(bounds : Bounds.t)
  =
  let { device; quartet; report } = target in
  let cuda =
    match device with
    | `Cpu -> false
    | `Cuda _ -> true
  in
  let { Expr.parameters; equations; return_vals; _ } = expr in
  let env =
    List.zip_exn parameters arguments
    |> Expr.Var.Map.of_alist_exn
    |> Map.merge_disjoint_exn const_ops
  in
  let unique_producer = Primitive.unique_producer expr in
  let reusable_qkv = lazy (Qkv_kernel.reusable expr) in
  let literals = ref Value.On_id.Map.empty in
  let read_atom (atom : Value.t Expr.Atom.t) ~env =
    match atom with
    | Var var -> Map.find_exn env var
    | Value value ->
      (match Map.find !literals value with
       | Some literal -> literal
       | None ->
         let tensor = Value.to_tensor_exn value in
         let literal = constant builder tensor, Tensor.shape tensor in
         literals := Map.add_exn !literals ~key:value ~data:literal;
         literal)
  in
  let reduction_axes shape = function
    | `All -> exclave_ Iarray.Local.init (Iarray.length (Shape.dims shape)) ~f:Fn.id
    | `Just dims -> exclave_ Iarray.Local.of_list (Nonempty_list.to_list dims)
  in
  (* OpenXLA's fast CPU min/max can discard a NaN in either operand. Preserve the NaN on
     each affected element or reduction slice, as the other backends do. *)
  let not_nan x = Openxla.Op.eq x x in
  let scalar var x =
    match Type.Packed.float_exn (Expr.Var.shape var).type_ with
    | Float -> Openxla.Op.scalar_f64 builder x
    | Float32 -> Openxla.Op.scalar_f32 builder (F32.of_f64 x)
    | Bfloat16 -> Openxla.Op.convert (Openxla.Op.scalar_f32 builder (F32.of_f64 x)) BF16
  in
  let propagate_nan var ~valid result =
    let nan =
      Openxla.Op.broadcast_in_dim_iarray
        (scalar var F64.nan)
        ~dims:(Expr.Var.dims var)
        ~axes:[::]
    in
    Openxla.Op.select ~mask:valid ~on_true:result ~on_false:nan
  in
  let reduce_extremum var (value, shape) ~dims ~keep_dims ~kind =
    let axes = reduction_axes shape dims in
    let result =
      match kind with
      | `Max -> Openxla.Op.reduce_max_iarray value ~axes ~keep_dims
      | `Min -> Openxla.Op.reduce_min_iarray value ~axes ~keep_dims
    in
    (* CUDA extrema propagate NaNs without an extra validity reduction. *)
    if cuda || not (Type.Packed.is_float (Shape.type_ shape))
    then result
    else (
      let valid = Openxla.Op.reduce_all_iarray (not_nan value) ~axes ~keep_dims in
      propagate_nan var ~valid result)
  in
  (* One barrier per block delays both recomputation and transposed operations until all
     their external inputs are available. Operators inside the block can still fuse. *)
  let read_operand =
    match Map.is_empty expr.replay_blocks with
    | true -> fun ~env _ -> read_atom ~env
    | false ->
      let inputs = Expr.replay_inputs expr in
      let barriers = Int.Table.create () in
      let protect ~env block =
        match Map.find inputs block with
        | None -> Expr.Var.Map.empty
        | Some inputs ->
          let vars = Set.to_list inputs in
          let operands =
            Iarray.of_list_map vars ~f:(fun var -> fst (Map.find_exn env var))
          in
          let values = Openxla.Op.optimization_barrier_many operands in
          List.foldi vars ~init:Expr.Var.Map.empty ~f:(fun i acc var ->
            Map.add_exn acc ~key:var ~data:values.:(i))
      in
      fun ~env var ->
        (match Map.find expr.replay_blocks var with
         | None -> read_atom ~env
         | Some block ->
           let protected =
             Hashtbl.find_or_add barriers block ~default:(fun () -> protect ~env block)
           in
           fun atom ->
             let value, shape = read_atom ~env atom in
             (match atom with
              (* Embedded literals need no replay dependency. Keep them available for
                 folding and handle constant divisors separately below. *)
              | Value _ -> value, shape
              | Var input -> Option.value (Map.find protected input) ~default:value, shape))
  in
  let check_replicas expected =
    if expected <> replicas
    then
      raise_s
        [%message "Unexpected replica count" (expected : int) ~actual:(replicas : int)]
  in
  let groups axis =
    check_replicas (Mesh.Axis.replicas axis);
    Openxla.Replica_groups.create (Mesh.Axis.groups axis)
  in
  let collective ?groups var (operation : Op.Collective.t) (x, shape) =
    let size =
      Option.value_map groups ~default:replicas ~f:Openxla.Replica_groups.group_size
    in
    match operation with
    | (Sum | Mean) when size = 1 -> x
    | Sum -> Openxla.Op.all_reduce_sum ?groups x
    | Mean ->
      (* A static divisor avoids a second rendezvous. Keep [Value.div]'s rounding. *)
      let count = scalar var (F64.of_int size) |> Openxla.Op.optimization_barrier in
      Openxla.Op.div (Openxla.Op.all_reduce_sum ?groups x) count
    | All_gather { replay_in_remat = _ } ->
      let row = Openxla.Op.reshape_iarray x (Iarray.append [: 1 :] (Shape.dims shape)) in
      if size = 1 then row else Openxla.Op.all_gather ?groups row ~axis:0 ~replicas
    | Sum_scatter ->
      let row =
        if size = 1 then x else Openxla.Op.reduce_scatter_sum ?groups x ~axis:0 ~replicas
      in
      Openxla.Op.reshape_iarray row (Expr.Var.dims var)
    | Permute targets -> Openxla.Op.collective_permute ?groups x ~targets
    | All_to_all { split_axis; concat_axis } ->
      Openxla.Op.all_to_all ?groups x ~split_axis ~concat_axis ~replicas
  in
  let index_add var ~base ~updates ~indices ~dim ~permutation =
    let dims = Expr.Var.dims var in
    let dim = Op.normalize_dim dims dim |> ok_exn in
    let size = dims.:(dim) in
    let vector, length = index_vector indices in
    let updates = Openxla.Op.reshape_iarray updates (Iarray.set dims dim length) in
    match base, dims with
    (* Inverting a permutation adds a kernel. In a CUDA sweep from 1 to 2,048 columns the
       gain was consistent for wide rows. Only a scatter into zeros can be replaced by a
       permutation of the updates. *)
    | None, [: rows; width :]
      when permutation && dim = 0 && rows = length && length > 0 && width >= 256 ->
      let least =
        match Type.Packed.float_exn (Expr.Var.shape var).type_ with
        | Float -> #0x1p-1074
        | Float32 | Bfloat16 -> #0x1p-126
      in
      restore_rows builder ~length ~order:vector ~least:(scalar var least) updates
    | None, _ | Some _, _ ->
      (* XLA gathers clamp, while XLA scatters discard out-of-range updates. Clamp before
         scattering to make the operations adjoints. *)
      let clamped =
        if length = 0
        then vector
        else clamp_indices builder ~dims:[: length :] ~size vector
      in
      let base =
        match base with
        | Some x -> x
        | None -> Openxla.Op.broadcast_in_dim_iarray (scalar var #0.0) ~dims ~axes:[::]
      in
      Openxla.Op.index_add base ~axis:dim ~indices:clamped ~updates
  in
  (* Constant folding also sees through broadcasts and other operations on literals. *)
  let constants = Hash_set.create (module Expr.Var) in
  let divisors = Hash_set.create (module Expr.Var) in
  let permutations = Hash_set.create (module Expr.Var) in
  let is_permutation = function
    | Expr.Atom.Var var -> Hash_set.mem permutations var
    | Value _ -> false
  in
  List.iter equations ~f:(fun { op; var } ->
    match op with
    | Binary (Div, _, divisor) ->
      (match divisor with
       | Var var -> Hash_set.add divisors var
       | Value _ -> ())
    (* A rank-one argsort covers the full flattened range. Reshaping preserves that
       property. Slices and batched sorts can miss rows, so they and all other producers
       stay on the ordinary scatter path. *)
    | Argsort _ when cuda && Iarray.length (Expr.Var.dims var) = 1 ->
      Hash_set.add permutations var
    | Reshape { value; dims = _ } when cuda && is_permutation value ->
      Hash_set.add permutations var
    | _ -> ());
  let is_constant (atom : Value.t Expr.Atom.t) =
    match atom with
    | Value _ -> true
    | Var var -> Hash_set.mem constants var
  in
  let checks = ref [] in
  let region env { Expr.Region.after = _; operands; results; body } =
    let arguments = List.map operands ~f:(fun atom -> fst (read_atom ~env atom)) in
    let child builder (body : Value.t Expr.t) args =
      let bounds = index_bounds ~replicas ~check_indices:bounds.nested body in
      let arguments =
        List.map2_exn body.parameters args ~f:(fun var x -> x, Expr.Var.shape var)
      in
      let values, _, valid =
        lower
          ~target
          ~replicas
          body
          arguments
          ~const_ops:Expr.Var.Map.empty
          ~builder
          ~bounds
      in
      values, valid
    in
    let values, valid =
      match body with
      | Expr.Cond { inputs; on_true; on_false } ->
        let predicate = List.hd_exn arguments in
        let #(args, captures) = List.split_n (List.tl_exn arguments) inputs in
        let #(yes, no) =
          List.split_n captures (List.length on_true.parameters - inputs)
        in
        let branch name body captured : Control.branch =
          if replicas > 1 && contains_collective body
          then
            invalid_arg
              "Fox.Control.cond: put collectives outside data-dependent branches";
          let builder = Openxla.Builder.create name in
          let parameters =
            List.mapi body.parameters ~f:(fun index var ->
              control_parameter builder ~index (Expr.Var.shape var))
          in
          let outputs, valid = child builder body parameters in
          { builder; operands = args @ captured; outputs; valid }
        in
        let ~outputs, ~valid =
          Control.conditional
            ~predicate
            ~on_true:(branch "then" on_true yes)
            ~on_false:(branch "else" on_false no)
        in
        outputs, valid
      | Expr.Scan { steps; reverse; carry; items; body } ->
        let #(states, rest) =
          List.split_n (List.map body.parameters ~f:Expr.Var.shape) carry
        in
        let #(items, captures) = List.split_n rest items in
        let outputs =
          List.drop (Nonempty_list.to_list body.return_vals) carry
          |> List.map ~f:Expr.Atom.shape
        in
        Scan_loop.lower
          ~arguments
          ~reverse
          builder
          ~parameter:control_parameter
          ~steps
          ~carry:states
          ~items
          ~outputs
          ~captures
          ~step:(fun builder ~arguments ~captures ->
            child builder body (arguments @ captures))
    in
    Option.iter valid ~f:(fun flag -> checks := flag :: !checks);
    List.fold2_exn (Nonempty_list.to_list results) values ~init:env ~f:(fun env var x ->
      Map.add_exn env ~key:var ~data:(x, Expr.Var.shape var))
  in
  let fold = Sparse_pullback.fold ?report ~cuda expr ~read:read_atom ~init:env ~region in
  let env =
    fold ~f:(fun env { var; op } ->
      let constant =
        match op with
        | Axis_index | Group_index _ -> false
        | _ -> (not (Op.is_collective op)) && List.for_all (Op.to_list op) ~f:is_constant
      in
      (* A barrier after a broadcast forces XLA to materialize the expanded tensor.
         Protect the smaller operand and let XLA fuse the broadcast with division. *)
      let protect_broadcast =
        match op with
        | Broadcast _ -> constant && Hash_set.mem divisors var
        | _ -> false
      in
      if constant && not protect_broadcast then Hash_set.add constants var;
      let constant_divisor =
        match op with
        | Binary (Div, _, divisor) -> is_constant divisor
        | _ -> false
      in
      let permutation =
        match op with
        | Scatter_add { indices; value = _; dim = _; size = _ } -> is_permutation indices
        | _ -> false
      in
      let source = op in
      let op = Op.map op ~f:(read_operand ~env var) in
      let shape = Op.map op ~f:snd |> Op.infer_shape_exn in
      let xla_op =
        match op with
        | Custom { primitive; operands } ->
          Primitive.lower
            primitive
            ~builder
            ~operands:(Iarray.map operands ~f:fst)
            ~shape
            ~target:device
            ~unique_producer:(unique_producer source)
            ~check_capacity:(fun ~overflow ->
              checks := Device_check.capacity ~overflow :: !checks)
        | Axis_index ->
          if replicas = 1
          then Openxla.Op.scalar_s64 builder #0L
          else Openxla.Op.replica_id builder
        | Group_index axis -> Openxla.Op.replica_rank builder ~groups:(groups axis)
        | Grouped { operation; axis; value } ->
          collective ~groups:(groups axis) var operation value
        | Psum x -> collective var Sum x
        | Pmean x -> collective var Mean x
        | All_gather { value; replicas } ->
          check_replicas replicas;
          collective var (All_gather { replay_in_remat = false }) value
        | Psum_scatter { value; replicas } ->
          check_replicas replicas;
          collective var Sum_scatter value
        | Fp8_pullback _ -> Operators_intf.Fp8.unsupported ()
        | Soft_cap { input = value, _; limit; part } ->
          soft_cap builder ~dims:(Expr.Var.dims var) ~limit ~part value
        | Online_log_softmax (input, _) ->
          if not cuda then invalid_arg "Fox.online_log_softmax: requires a CUDA jit";
          Online_log_softmax.lower ?report input
        | Fused_qkv { qkv = qkv, _; cos = cos, _; sin = sin, _; eps; query_scale; pass }
          ->
          if not cuda then invalid_arg "Fox.fused_qkv: requires a CUDA jit";
          let pass =
            match pass with
            | `Forward -> `Forward
            | `Tangent (dx, _) -> `Tangent dx
            | `Backward (dy, _) -> `Backward dy
          in
          let reuse =
            match pass with
            | `Backward _ -> Set.mem (Lazy.force reusable_qkv) var
            | `Forward | `Tangent _ -> false
          in
          Qkv_kernel.lower qkv ~reuse ~cos ~sin ~eps ~query_scale ~pass
        | Fused_attention { qkv = qkv, _; seed = seed, _; rate; window; pass } ->
          if not cuda then invalid_arg "Fox.fused_attention: requires a CUDA jit";
          fused_attention qkv ~seed ~rate ~window ~pass
        | Fused_grouped_attention op ->
          if not cuda then invalid_arg "Fox.fused_grouped_attention: requires a CUDA jit";
          fused_grouped_attention op ~time:(Expr.Var.dims var).:(1) ~checks
        | Fused_layer_norm { input = input, _; weight = weight, _; eps; kind; pass } ->
          if not cuda then Operators_intf.Layer_norm.requires_cuda kind;
          Layer_norm_kernel.lower
            builder
            input
            ~kind
            ~weight
            ~eps
            ~pass:(Operators_intf.Layer_norm.map pass ~f:fst)
        | Quartet_linear { input = input, _; weight = weight, _; key = key, _; pass } ->
          Quartet_linear.lower
            builder
            ~kernels:(Lazy.force quartet)
            ~random_bits:(random_bits builder)
            ~key
            ~weight
            ~pass:(Operators_intf.Quartet.map pass ~f:fst)
            input
        | Random_bits { key = key, _; dims } -> random_bits builder ~key ~dims
        | Ragged_dot { lhs = lhs, _; rhs = rhs, _; ids = ids, _; groups; mode } ->
          if not cuda then invalid_arg "Fox.ragged_dot: requires a CUDA jit";
          let module R = Openxla.Op.Ragged_dot in
          let partition () = R.of_ids builder ~groups ids in
          (match mode with
           | `Matmul -> R.matmul (partition ()) ~lhs ~rhs
           | `Matmul_transposed -> R.matmul_transposed (partition ()) ~lhs ~rhs
           | `Outer_sum ->
             Grouped_outer.lower ~builder ~groups ~ids ~lhs ~rhs ~fallback:(fun () ->
               R.outer_sum (partition ()) ~lhs ~rhs))
        | Argsort { value = value, _; dim; descending } ->
          Openxla.Op.argsort value ~axis:dim ~descending
        | Cast ((value, shape), type_) ->
          if Type.Packed.equal type_ (T Int64) && Type.Packed.is_float (Shape.type_ shape)
          then saturated_int64 builder value shape
          else Openxla.Op.convert value (element_type type_)
        | Argmax { value; dim; keep_dims } -> xla_argmax builder value ~dim ~keep_dims
        | Take_along_axis { value = value, shape; dim; indices } ->
          let offsets =
            along_axis_offsets builder ~dims:(Shape.dims shape) ~dim indices
          in
          let flat, _ = index_vector (value, shape) in
          Openxla.Op.reshape_iarray
            (Openxla.Op.index_select flat ~axis:0 ~indices:offsets)
            (Expr.Var.dims var)
        | Scatter_add_along_axis { value; dim; indices; size } ->
          scatter_add_along_axis
            builder
            ~dims:(Expr.Var.dims var)
            ~dim
            ~indices
            ~size
            ~zero:(scalar var #0.0)
            value
        | Unary (kind, (a, _)) ->
          let f =
            match kind with
            | Neg -> Openxla.Op.neg
            | Sin -> Openxla.Op.sin
            | Cos -> Openxla.Op.cos
            | Sqrt -> Openxla.Op.sqrt
            | Exp -> Openxla.Op.exp
            | Log -> Openxla.Op.log
            | Sigmoid -> Openxla.Op.sigmoid
            | Tanh -> Openxla.Op.tanh
            | Erf -> Openxla.Op.erf
            | Round_e4m3fn -> Openxla.Op.round_f8e4m3fn
            | Round_e5m2 -> Openxla.Op.round_f8e5m2
          in
          f a
        | Binary (kind, (a, _), (b, _)) ->
          let extremum result =
            if Type.Packed.is_float (Expr.Var.shape var).type_
            then
              propagate_nan var ~valid:(Openxla.Op.bit_and (not_nan a) (not_nan b)) result
            else result
          in
          (match kind with
           | Add -> Openxla.Op.add a b
           | Sub -> Openxla.Op.sub a b
           | Mul -> Openxla.Op.mul a b
           | Div ->
             (* A rounded reciprocal can turn [x / x] into a value just below one and
                amplify the error in the derivative at small [x]. *)
             let b = if constant_divisor then Openxla.Op.optimization_barrier b else b in
             Openxla.Op.div a b
           | Maximum -> extremum (Openxla.Op.max a b)
           | Minimum -> extremum (Openxla.Op.min a b)
           | Eq -> Openxla.Op.eq a b
           | Gt -> Openxla.Op.gt a b
           | Lt -> Openxla.Op.lt a b)
        | Select { mask = mask, _; on_true = on_true, _; on_false = on_false, _ } ->
          Openxla.Op.select ~mask ~on_true ~on_false
        | Matmul { lhs = a, lhs; rhs = b, rhs; precision; out_type } ->
          (match Type.Packed.matmul_result_exn ~input:(Shape.type_ lhs) ~out_type with
           | `Bfloat16_to_float32 -> Openxla.Op.matmul_f32 ~precision a b
           | `Bfloat16 ->
             (* CUDA matrix GEMMs accumulate in Float32 and can round directly into the
                destination. A separate convert can materialize an entire Float32
                activation. Keep the explicit accumulator for vectors and CPU. *)
             let matrix shape = Iarray.length (Shape.dims shape) >= 2 in
             if cuda && matrix lhs && matrix rhs
             then Openxla.Op.matmul ~precision a b
             else Openxla.Op.convert (Openxla.Op.matmul_f32 ~precision a b) BF16
           | `Native -> Openxla.Op.matmul ~precision a b)
        | Transpose (a, shape) ->
          let rank = Iarray.length (Shape.dims shape) in
          Openxla.Op.transpose_iarray a (Op.transpose_axes ~rank)
        | Permute { value = a, _; axes } -> Openxla.Op.transpose_iarray a axes
        | Sum { value = value, in_shape; dims; keep_dims } ->
          Openxla.Op.reduce_sum_iarray
            value
            ~axes:(reduction_axes in_shape dims)
            ~keep_dims
        | Max { value; dims; keep_dims } ->
          reduce_extremum var value ~dims ~keep_dims ~kind:`Max
        | Min { value; dims; keep_dims } ->
          reduce_extremum var value ~dims ~keep_dims ~kind:`Min
        | Broadcast { value = value, in_shape; dims = out_dims } ->
          let value =
            if protect_broadcast then Openxla.Op.optimization_barrier value else value
          in
          let rank = Iarray.length (Shape.dims in_shape) in
          let padding = Iarray.length out_dims - rank in
          let axes = Iarray.Local.init rank ~f:(fun i -> padding + i) in
          Openxla.Op.broadcast_in_dim_iarray value ~dims:out_dims ~axes
        | Reshape { value = value, in_shape; dims } ->
          (* Resolve -1 using Fox's shape rules before passing dimensions to OpenXLA. *)
          let shape = Op.infer_shape_exn (Reshape { value = in_shape; dims }) in
          Openxla.Op.reshape_iarray value (Shape.dims shape)
        | Slice { value = value, in_shape; dim; start; stop } ->
          let dims = Shape.dims in_shape in
          let dim = Op.normalize_dim dims dim |> ok_exn in
          let starts =
            Iarray.Local.init (Iarray.length dims) ~f:(fun i ->
              if i = dim then start else 0)
          in
          let limits =
            Iarray.Local.mapi dims ~f:(fun i n -> if i = dim then stop else n)
          in
          Openxla.Op.slice_iarray value ~starts ~limits
        | Concat { values; dim } ->
          let operands = Iarray.Local.of_list_map (Nonempty_list.to_list values) ~f:fst in
          Openxla.Op.concatenate_iarray operands ~axis:dim
        | Update_slice { base = base, shape; dim; start = start, _; update = update, _ }
          ->
          let dims = Shape.dims shape in
          let dim = Op.normalize_dim dims dim |> ok_exn in
          let zero = Openxla.Op.scalar_s64 builder #0L in
          let starts =
            Iarray.Local.init (Iarray.length dims) ~f:(fun i ->
              if i = dim then start else zero)
          in
          Openxla.Op.dynamic_update_slice base ~update ~starts [@nontail]
        | Gather { value = value, _; dim; indices } ->
          let vector, _ = index_vector indices in
          let slices = Openxla.Op.index_select value ~axis:dim ~indices:vector in
          Openxla.Op.reshape_iarray slices (Expr.Var.dims var)
        | Scatter_add { value = updates, _; dim; indices; size = _ } ->
          index_add var ~base:None ~updates ~indices ~dim ~permutation
        | Index_add { base = base, _; updates = updates, _; dim; indices } ->
          index_add var ~base:(Some base) ~updates ~indices ~dim ~permutation:false
      in
      Map.add_exn env ~key:var ~data:(xla_op, shape))
  in
  let ops, shapes =
    Nonempty_list.map return_vals ~f:(fun atom -> read_atom atom ~env)
    |> Nonempty_list.to_list
    |> List.unzip
  in
  let valid =
    let indices =
      Option.map (indices_valid ~builder ~env bounds.here) ~f:Device_check.indices
    in
    Device_check.all builder (Option.to_list indices @ !checks)
  in
  ops, shapes, valid
;;

let xla_subcomp ~target ~replicas ~aliases expr arguments ~const_ops ~builder ~bounds =
  let ops, shapes, valid =
    lower ~target ~replicas expr arguments ~const_ops ~builder ~bounds
  in
  let ~outputs, ~out_shapes, ~check =
    Device_check.finish builder ~replicas ~outputs:ops ~shapes valid
  in
  let aliases = Iarray.Local.of_list aliases in
  let computation =
    Openxla.Computation.tuple_iarray ~aliases (Iarray.Local.of_list outputs)
  in
  ~computation, ~out_shapes, ~check
;;

let donation_aliases expr = infer_aliases ~donate_captures:true expr

(* An explicit weight update can reuse its input even when differentiation reads that
   weight on several paths. The compiler decides when reuse is safe. *)
let aliases_with_donors ~donate_captures expr donors =
  let inferred = infer_aliases ~donate_captures expr in
  let rec assign donors available =
    match donors with
    | [] -> []
    | parameter :: rest ->
      let input = List.nth_exn expr.Expr.parameters parameter in
      (match
         List.find available ~f:(fun (_, output) ->
           Shape.equal (Expr.Var.shape input) (Expr.Atom.shape output))
       with
       | None -> assign rest available
       | Some (output, _) ->
         let available = List.filter available ~f:(fun (index, _) -> index <> output) in
         { Openxla.Computation.parameter; output } :: assign rest available)
  in
  match donors with
  | [] -> inferred
  | _ ->
    (* Prefer an existing single-use path over an arbitrary output of the same shape. *)
    let selected, other =
      List.partition_tf inferred ~f:(fun alias ->
        List.mem donors alias.parameter ~equal:Int.equal)
    in
    let unpaired =
      List.filter donors ~f:(fun i ->
        not (List.exists selected ~f:(fun a -> a.parameter = i)))
    in
    let available =
      List.filter_mapi (Nonempty_list.to_list expr.return_vals) ~f:(fun i output ->
        if List.exists selected ~f:(fun a -> a.output = i) then None else Some (i, output))
    in
    let extra = assign unpaired available in
    selected
    @ extra
    @ List.filter other ~f:(fun a ->
      not (List.exists extra ~f:(fun paired -> paired.output = a.output)))
;;

let build_computation
  ?client
  ?(print_hlo = false)
  ?(donate_captures = true)
  ~replicas
  ~donors
  ~bounds
  (expr : Value.t Expr.t)
  =
  (* A fresh builder per compilation. An XLA builder records its first error and replays
     it from every subsequent [build], so a single process-global builder would let one
     failed compilation poison every later (even unrelated, valid) one. *)
  let builder = Openxla.Builder.create "xla_call" in
  let arguments =
    List.mapi expr.parameters ~f:(fun index { name; shape } ->
      parameter builder ~index ~name shape)
  in
  (* Remaining captures follow the inputs. Explicit retracing and [xla_callable] keep all
     captures here so the same executable accepts new values. *)
  let num_params = List.length expr.parameters in
  let const_ops =
    Map.to_alist expr.consts
    |> List.mapi ~f:(fun i (var, _value) ->
      ( var
      , parameter
          builder
          ~index:(num_params + i)
          ~name:(Expr.Var.name var)
          (Expr.Var.shape var) ))
    |> Expr.Var.Map.of_alist_exn
  in
  let aliases = aliases_with_donors ~donate_captures expr donors in
  let ~computation, ~out_shapes, ~check =
    xla_subcomp
      ~target:(target ~print_hlo client)
      ~replicas
      ~aliases
      expr
      arguments
      ~const_ops
      ~builder
      ~bounds
  in
  if print_hlo
  then Openxla.Computation.to_hlo_text computation |> String.strip |> print_endline;
  ~computation, ~out_shapes, ~check
;;

let compile ?client ?print_hlo ?donate_captures ?dispatch ~donors ~bounds expr =
  let ~computation, ~out_shapes, ~check =
    build_computation ?client ?print_hlo ?donate_captures ~replicas:1 ~donors ~bounds expr
  in
  Runtime.compile ?client ?dispatch ~out_shapes ~check ~donors computation
;;

(* A view or gather only selects existing values. A concatenation also inherits a single
   source when every input selects from the same table. This lets the range recorded for
   one upload prove all its uses. If that proof fails, only check the selected entries,
   since other rows of the source might be invalid. *)
let checks_by_source (expr : Value.t Expr.t) bounds =
  if Map.is_empty bounds
  then Expr.Var.Map.empty
  else (
    let sources = Hashtbl.create (module Expr.Var) in
    let source var = Option.value (Hashtbl.find sources var) ~default:var in
    List.iter expr.equations ~f:(fun { var; op } ->
      let record data =
        match var.shape.type_ with
        | T Int64 -> Hashtbl.set sources ~key:var ~data
        | T Bool | T Float | T Float32 | T Bfloat16 -> ()
      in
      let from_same_source first rest =
        match first with
        | Expr.Atom.Value _ -> ()
        | Var v ->
          let first = source v in
          if List.for_all rest ~f:(function
               | Expr.Atom.Var v -> Expr.Var.equal first (source v)
               | Value _ -> false)
          then record first
      in
      match op with
      | Slice { value; dim = _; start = _; stop = _ }
      | Reshape { value; dims = _ }
      | Broadcast { value; dims = _ }
      | Gather { value; dim = _; indices = _ } -> from_same_source value []
      | Concat { values = first :: rest; dim = _ } -> from_same_source first rest
      (* Without a known source, no upload summary can discharge this check. *)
      | _ -> ());
    Map.fold bounds ~init:Expr.Var.Map.empty ~f:(fun ~key ~data checks ->
      Map.add_multi checks ~key:(source key) ~data:(key, data)))
;;

let check_host_indices ~direct checks remaining var value =
  match Map.find checks var with
  | None -> value
  | Some views ->
    let validate =
      match direct with
      | `Snapshot -> false
      | `Validate -> true
    in
    (* Return the same snapshot whose range discharges the view checks. Captures can
       become literals, while arguments and retraced captures are uploaded at runtime. *)
    let value, maximum =
      if (not validate) || List.exists views ~f:(fun (v, _) -> not (Expr.Var.equal v var))
      then Runtime.snapshot_indices value
      else value, None
    in
    List.iter views ~f:(fun (checked, size) ->
      if validate && Expr.Var.equal var checked && not (is_device value)
      then (
        Tensor.check_indices_exn (Value.to_tensor_exn value) ~size;
        remaining := Map.remove !remaining checked)
      else if Option.exists maximum ~f:(fun i -> i < size)
              || Runtime.indices_in_bounds value ~size
      then remaining := Map.remove !remaining checked);
    value
;;

(* Replace small host captures with literal atoms before selecting executable variants.
   Each variant must see the same bits, even if the original host data later changes.
   Removing their variables also keeps donation aliases aligned with XLA parameters. *)
let embed_small_captures ?(keep = Value.On_id.Set.empty) expr =
  Expr.inline_consts expr ~f:(fun value ->
    if is_device value || Set.mem keep value
    then None
    else
      Tensor.Private.copy_if_small (Value.to_tensor_exn value) ~max_bytes:1024
      |> Option.map ~f:Value.of_tensor)
;;

(* Leave indexed captures in the environment so the device can check them. A host check
   here could reject an untaken branch or only one process. *)
let prepare_checked ~replicas ~check_indices expr =
  let bounds = index_bounds ~replicas ~check_indices expr in
  let keep =
    Map.fold bounds.here ~init:Value.On_id.Set.empty ~f:(fun ~key ~data:_ keep ->
      match Map.find expr.Expr.consts key with
      | None -> keep
      | Some value -> Set.add keep value)
  in
  embed_small_captures ~keep expr, bounds
;;

(* Device captures keep their original owner so explicit release and donation remain
   observable. The trace owns only the uploads it made itself. *)
let with_uploads ?client ~transfers f =
  let uploaded = ref [] in
  let snapshot ~device value =
    match is_device value with
    | true -> value
    | false ->
      let copy = device_put ?client ~device ~transfers value in
      uploaded := copy :: !uploaded;
      copy
  in
  match f snapshot with
  | result -> result
  | exception exn ->
    List.iter !uploaded ~f:release;
    raise exn
;;

let with_snapshot ?client ~transfers f =
  with_uploads ?client ~transfers (fun snapshot -> f (snapshot ~device:0))
;;

let replicate ~client ~transfers values =
  if List.exists values ~f:is_device
  then invalid_arg "Fox: only host tensors can be replicated";
  with_uploads ~client ~transfers (fun upload ->
    Iarray.init (Openxla.Client.local_device_count client) ~f:(fun device ->
      List.map values ~f:(upload ~device)))
;;

let unpack_replicas (type a) (module T : Treeable_intf.S with type t = a) ~def rows =
  match Iarray.map rows ~f:(fun row -> Value_tree.unflatten row ~def |> T.t_of_tree) with
  | result -> result
  | exception exn ->
    Iarray.iter rows ~f:(List.iter ~f:release);
    raise exn
;;

let device_put_replicated
  (type a)
  (module T : Treeable_intf.S with type t = a)
  ~client
  ?(transfers = Transfers.create ())
  (value : a)
  =
  let tree = T.tree_of_t value in
  let copies = replicate ~client ~transfers (Value_tree.flatten tree) in
  unpack_replicas (module T) ~def:(Value_tree.to_def tree) copies
;;

let device_put_sharded
  (type a)
  (module T : Treeable_intf.S with type t = a)
  ~client
  ?(transfers = Transfers.create ())
  make_shard
  =
  let local = Openxla.Client.local_device_count client in
  let first = Openxla.Client.process_index client * local in
  with_uploads ~client ~transfers (fun upload ->
    Iarray.init local ~f:(fun device ->
      T.tree_of_t (make_shard ~replica:(first + device))
      |> Value_tree.map ~f:(fun x ->
        if is_device x then invalid_arg "Fox: expected a host tensor for each shard";
        upload ~device x)
      |> T.t_of_tree))
;;

let snapshot ?client ~transfers expr =
  with_snapshot ?client ~transfers (fun f -> Expr.map_consts expr ~f)
;;

let compile_for_host ?client ?print_hlo ~bounds expr =
  let run = compile ?client ?print_hlo ~donors:[] ~bounds expr in
  fun args consts ->
    run
      ~transfers:(Transfers.create ())
      ~result:`Host
      (List.map args ~f:Value.of_tensor)
      (List.map consts ~f:Value.of_tensor)
    |> List.map ~f:Value.to_tensor_exn
;;

let xla_callable ?client ?print_hlo ?(check_indices = true) expr =
  let bounds = index_bounds ~replicas:1 ~check_indices expr in
  let run = compile_for_host ?client ?print_hlo ~bounds expr in
  Staged.stage (fun args consts -> run args consts |> Nonempty_list.of_list_exn)
;;

module Cache_key = struct
  type t =
    { donor_positions : int list
    ; device_index_checks : bool
    }
  [@@deriving compare, hash, sexp_of]
end

(* [Stdlib.Hashtbl.Make] accepts [phys_equal] directly, so we can hash the opaque ID
   without defining an ordering on handles. Donating one handle must leave other owners of
   the same buffer alive. *)
module Donor_table = Stdlib.Hashtbl.Make (struct
    type t = Value.t

    let equal = phys_equal
    let hash (Value.T { id; shape = _; type_id = _; value = _ }) = (id :> int)
  end)

let donor_positions ~inputs ~selected =
  match selected with
  | [] -> []
  | [ value ] ->
    (match List.findi inputs ~f:(fun _ input -> phys_equal value input) with
     | None -> invalid_arg "Fox: only inputs can be donated"
     | Some (index, _) -> [ index ])
  | selected ->
    (* Traversing inputs once gives sorted positions. Consume each request on its first
       occurrence, even if the same value is present in several leaves. *)
    let donors = Donor_table.create (List.length selected) in
    List.iter selected ~f:(fun x -> Donor_table.replace donors x ());
    let positions =
      List.filter_mapi inputs ~f:(fun i x ->
        if Donor_table.mem donors x
        then (
          Donor_table.remove donors x;
          Some i)
        else None)
    in
    if Donor_table.length donors <> 0 then invalid_arg "Fox: only inputs can be donated";
    positions
;;

(* A single trace may need several executables. Donation and the location of index tensors
   can change without changing the function's typed inputs. *)
let specialize
  ?client
  ?print_hlo
  ~transfers
  ~result
  ~retrace
  ~check_indices
  ~dispatch
  cache
  (expr : Value.t Expr.t)
  =
  let bounds = index_bounds ~replicas:1 ~check_indices expr in
  let checks = checks_by_source expr bounds.here in
  let check_host_indices = check_host_indices ~direct:`Validate checks in
  let expr, after_captures =
    if Map.is_empty bounds.here
    then expr, bounds.here
    else (
      let remaining = ref bounds.here in
      let expr =
        Expr.mapi_consts expr ~f:(fun ~key ~data -> check_host_indices remaining key data)
      in
      expr, !remaining)
  in
  (* Share one executable with device index checks across all combinations of input
     proofs. Only fixed captures can permanently discharge a check, since retracing can
     supply different captures to the same executable. *)
  let fallback_bounds =
    if retrace then bounds else { bounds with here = after_captures }
  in
  let expr =
    if retrace then expr else embed_small_captures expr |> snapshot ?client ~transfers
  in
  let consts = Map.data expr.consts in
  fun ~donors inputs ->
    let inputs, device_index_checks =
      if Map.is_empty after_captures
      then inputs, bounds.nested
      else (
        let remaining = ref after_captures in
        let inputs =
          List.map2_exn expr.parameters inputs ~f:(check_host_indices remaining)
        in
        inputs, bounds.nested || not (Map.is_empty !remaining))
    in
    let key : Cache_key.t = { donor_positions = donors; device_index_checks } in
    let callable =
      Hashtbl.find_or_add cache key ~default:(fun () ->
        let bounds = if device_index_checks then fallback_bounds else Bounds.empty in
        compile ?client ?print_hlo ~dispatch ~donate_captures:retrace ~donors ~bounds expr)
    in
    callable ~transfers ~result inputs consts, expr.out_tree_def
;;

module Program = struct
  type t = unit Expr.t [@@deriving compare, hash, sexp_of]
end

let jit
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ?client
  ?print_hlo
  ?(retrace = false)
  ?(check_indices = true)
  ?(dispatch = `Blocking)
  ?(result = `Device)
  ?(donate = fun _ -> [])
  ?(transfers = Transfers.create ())
  ~f
  ()
  : (in_ -> out) Staged.t
  =
  let trace in_tree_def = build_expr (module In) (module Out) ~f ~in_tree_def in
  let specialize =
    specialize ?client ?print_hlo ~transfers ~result ~retrace ~check_indices ~dispatch
  in
  let executables () = Hashtbl.create (module Cache_key) in
  let lookup =
    if retrace
    then (
      (* Read changing captures on each call, sharing only the compiled code. *)
      let programs = Hashtbl.create (module Program) in
      fun in_tree_def ->
        let expr = trace in_tree_def in
        let program = Expr.map expr ~f:(fun _ -> ()) in
        let cache = Hashtbl.find_or_add programs program ~default:executables in
        specialize cache expr)
    else (
      let traces = Hashtbl.create (module Value_tree.Def) in
      fun in_tree_def ->
        Hashtbl.find_or_add traces in_tree_def ~default:(fun () ->
          specialize (executables ()) (trace in_tree_def)))
  in
  Staged.stage (fun input ->
    let input_tree = In.tree_of_t input in
    let in_tree_def = Value_tree.to_def input_tree in
    let inputs = Value_tree.flatten input_tree in
    let donors = donor_positions ~inputs ~selected:(donate input) in
    let outputs, def = lookup in_tree_def ~donors inputs in
    match Value_tree.unflatten outputs ~def |> Out.t_of_tree with
    | result -> result
    | exception exn ->
      List.iter outputs ~f:release;
      raise exn)
;;

(* Choose a single executable for the group. A process cannot know whether remote shards
   satisfy a bound. Keep the collective check in that case, even if every local input is
   known to be valid. *)
let replica_checks ~all_local (expr : Value.t Expr.t) ~bounds ~consts =
  if Bounds.is_empty bounds
  then fun inputs -> inputs, false
  else if bounds.nested || not all_local
  then fun inputs -> inputs, true
  else (
    let bounds = bounds.here in
    let checks = checks_by_source expr bounds in
    let snapshot = check_host_indices ~direct:`Snapshot checks in
    let keys = Map.keys expr.consts in
    let after_captures =
      Iarray.map consts ~f:(fun row ->
        let remaining = ref bounds in
        List.iter2_exn keys row ~f:(fun var value ->
          ignore (snapshot remaining var value : Value.t));
        !remaining)
    in
    fun inputs ->
      let checked = ref false in
      let inputs =
        Iarray.map2_exn inputs after_captures ~f:(fun row bounds ->
          let remaining = ref bounds in
          let row = List.map2_exn expr.parameters row ~f:(snapshot remaining) in
          if not (Map.is_empty !remaining) then checked := true;
          row)
      in
      inputs, !checked)
;;

let per_replica
  (type a)
  (module In : Treeable.S with type t = a)
  ~local_devices
  ~name
  ~donate
  ~specialize
  =
  let traces = Hashtbl.create (module Value_tree.Def) in
  Staged.stage (fun shards ->
    let count = Iarray.length shards in
    if count <> local_devices
    then
      invalid_arg
        [%string "%{name}: expected %{local_devices#Int} local inputs, got %{count#Int}"];
    let flatten input =
      let tree = In.tree_of_t input in
      let values = Value_tree.flatten tree in
      (* A nested call must fail before specialization can trace, upload captures or
         populate the executable cache, even if only the last input is a tracer. *)
      List.iter values ~f:Value.Private.check_concrete;
      ( ~def:(Value_tree.to_def tree)
      , ~donors:(donor_positions ~inputs:values ~selected:(donate input))
      , ~values )
    in
    let ~def, ~donors, ~values = flatten shards.:(0) in
    let inputs =
      Iarray.mapi shards ~f:(fun device shard ->
        if device = 0
        then values
        else (
          let ~def:other, ~donors:positions, ~values = flatten shard in
          if Value_tree.Def.compare def other <> 0
          then (
            let message = [%string "%{name}: input trees, shapes and types must agree"] in
            raise_s
              [%message
                message
                  (device : int)
                  ~expected:(def : Value_tree.Def.t)
                  ~actual:(other : Value_tree.Def.t)]);
          if not ([%equal: int list] positions donors)
          then
            invalid_arg
              [%string "%{name}: donate the same input positions on every replica"];
          values))
    in
    let run = Hashtbl.find_or_add traces def ~default:(fun () -> specialize def) in
    run ~donors inputs)
;;

(* Validate each scope before uploading captures or donating inputs. Equal local shapes
   alone cannot detect another ordering of a mesh used inside a scan or branch. *)
let rec check_collective_mesh ~mesh (expr : Value.t Expr.t) =
  List.iter expr.equations ~f:(fun { var = _; op } ->
    match op with
    | Group_index axis | Grouped { axis; value = _; operation = _ } ->
      let name = Mesh.Axis.name axis in
      if not (Iarray.mem (Mesh.axes mesh) axis ~equal:Mesh.Axis.equal)
      then
        raise_s [%message "Fox.shard_map: collective uses another mesh" (name : string)]
    | _ -> ());
  List.iter expr.regions ~f:(fun region ->
    match region.body with
    | Scan { body; steps = _; reverse = _; carry = _; items = _ } ->
      check_collective_mesh ~mesh body
    | Cond { inputs = _; on_true; on_false } ->
      check_collective_mesh ~mesh on_true;
      check_collective_mesh ~mesh on_false)
;;

let pmap
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~client
  ?sharding
  ?print_hlo
  ?(check_indices = true)
  ?(dispatch = `Blocking)
  ?(result = `Device)
  ?(donate = fun _ -> [])
  ?(transfers = Transfers.create ())
  ~f
  ()
  : (in_ iarray -> out iarray) Staged.t
  =
  let name = if Option.is_some sharding then "Fox.shard_map" else "Fox.pmap" in
  let local_devices = Openxla.Client.local_device_count client in
  let replicas = Openxla.Client.device_count client in
  Option.iter sharding ~f:(fun (~mesh, ~input, ~output) ->
    let expected = Mesh.replicas mesh in
    if expected <> replicas
    then
      raise_s
        [%message
          "Fox.shard_map: mesh and client differ" (expected : int) (replicas : int)];
    Sharding.Tree.check_mesh input ~mesh;
    Sharding.Tree.check_mesh output ~mesh);
  let specialize in_tree_def =
    Option.iter sharding ~f:(fun (~mesh:_, ~input, ~output:_) ->
      Sharding.Tree.check_local input in_tree_def);
    let expr, bounds =
      Fox_effect.Private.with_axis_size ~replicas ~f:(fun () ->
        build_expr (module In) (module Out) ~f ~in_tree_def)
      |> prepare_checked ~replicas ~check_indices
    in
    Option.iter sharding ~f:(fun (~mesh, ~input:_, ~output) ->
      Sharding.Tree.check_local output expr.out_tree_def;
      check_collective_mesh ~mesh expr);
    (* A device capture names just one buffer. Keep placement explicit and only replicate
       host captures, once per typed trace. *)
    if Map.exists expr.consts ~f:is_device
    then
      invalid_arg
        [%string "%{name}: pass device values as inputs instead of capturing them"];
    let consts = replicate ~client ~transfers (Map.data expr.consts) in
    let prepare =
      replica_checks ~all_local:(local_devices = replicas) expr ~bounds ~consts
    in
    let cache = Hashtbl.create (module Cache_key) in
    let compile
      ({ donor_positions = donors; device_index_checks = checked } : Cache_key.t)
      =
      let bounds = if checked then bounds else Bounds.empty in
      let ~computation, ~out_shapes, ~check =
        build_computation
          ~client
          ?print_hlo
          ~donate_captures:false
          ~replicas
          ~donors
          ~bounds
          expr
      in
      Runtime.compile_replicated ~client ~dispatch ~out_shapes ~check ~donors computation
    in
    fun ~donors inputs ->
      let inputs, device_index_checks = prepare inputs in
      let key : Cache_key.t = { donor_positions = donors; device_index_checks } in
      let run = Hashtbl.find_or_add cache key ~default:(fun () -> compile key) in
      let outputs = run ~transfers ~result ~inputs ~consts in
      unpack_replicas (module Out) ~def:expr.out_tree_def outputs
  in
  per_replica (module In) ~name ~local_devices ~donate ~specialize
;;

let jit'
  ?client
  ?print_hlo
  ?retrace
  ?check_indices
  ?dispatch
  ?result
  ?donate
  ?transfers
  ~f
  ()
  =
  jit
    (module Value)
    (module Value)
    ?client
    ?print_hlo
    ?retrace
    ?check_indices
    ?dispatch
    ?result
    ?donate
    ?transfers
    ~f
    ()
;;

let lower_body
  ?client
  ~print_hlo
  ~replicas
  builder
  (expr : Value.t Expr.t)
  ~bounds
  ~arguments
  ~captures
  =
  let pair var op = op, Expr.Var.shape var in
  let arguments = List.map2_exn expr.parameters arguments ~f:pair in
  let const_ops =
    List.map2_exn (Map.keys expr.consts) captures ~f:(fun var op -> var, pair var op)
    |> Expr.Var.Map.of_alist_exn
  in
  let target = target ~print_hlo client in
  let ops, _, valid =
    lower ~target ~replicas expr arguments ~const_ops ~builder ~bounds
  in
  ops, valid
;;

include Control.Make (struct
    type bounds = Bounds.t

    let unchecked = Bounds.empty
    let parameter = control_parameter
    let prepare = prepare_checked ~replicas:1

    let snapshot ?client ~transfers captures =
      with_snapshot ?client ~transfers (fun f -> List.map captures ~f)
    ;;

    let lower ?client = lower_body ?client ~replicas:1
  end)

let scan_items sequences =
  let module Def = Value_tree.Def in
  let leading_axis (shape : Shape.t) =
    if Iarray.is_empty shape.dims
    then invalid_arg "Fox.pmap_scan: each input must have a leading axis";
    shape.dims.:(0)
  in
  let steps =
    match Def.flatten sequences with
    | [] -> invalid_arg "Fox.pmap_scan: expected at least one input sequence"
    | first :: _ -> leading_axis first
  in
  let items =
    Def.map sequences ~f:(fun shape ->
      if leading_axis shape <> steps
      then invalid_arg "Fox.pmap_scan: input sequences must have the same length";
      { shape with
        dims = Iarray.sub shape.dims ~pos:1 ~len:(Iarray.length shape.dims - 1)
      })
  in
  ~steps, ~items
;;

let pmap_scan
  (type a b c)
  (module In : Treeable.S with type t = a * b)
  (module Out : Treeable.S with type t = a * c)
  ~client
  ?(print_hlo = false)
  ?(check_indices = true)
  ?(dispatch = `Blocking)
  ?(result = `Device)
  ?(donate = fun _ -> [])
  ?(transfers = Transfers.create ())
  ~f
  ()
  =
  let module Def = Value_tree.Def in
  let local_devices = Openxla.Client.local_device_count client in
  let replicas = Openxla.Client.device_count client in
  let pair def =
    let carry = Def.get_exn def "fst" in
    let other = Def.get_exn def "snd" in
    if Def.compare def (Def.pair carry other) <> 0
    then invalid_arg "Fox.pmap_scan: expected exactly two fields, fst and snd";
    ~carry, ~other
  in
  let specialize input_def =
    let ~carry:carry_def, ~other:sequences = pair input_def in
    let ~steps, ~items = scan_items sequences in
    let trace (carry, item) =
      let next, output = f (carry, item) in
      (* A step can return its incoming carry as the output. Give each input leaf a fresh
         identity so a swapped spec cannot pass by aliasing that output. *)
      let first tree = Value_tree.get_exn tree "fst" |> Value_tree.flatten in
      let input =
        In.tree_of_t (carry, item)
        |> Value_tree.map ~f:(fun (Value.T { value; type_id; shape; id = _ }) ->
          Value.create ~value ~type_id ~shape)
      in
      let probe, _ = In.t_of_tree input in
      let before = first input in
      let after = Out.tree_of_t (probe, output) |> first in
      if not (List.equal phys_equal before after)
      then invalid_arg "Fox.pmap_scan: both step specs must put the carry first";
      next, output
    in
    let expr =
      Fox_effect.Private.with_axis_size ~replicas ~f:(fun () ->
        build_expr
          (module In)
          (module Out)
          ~f:trace
          ~in_tree_def:(Def.pair carry_def items))
    in
    let ~carry:next, ~other:outputs = pair expr.out_tree_def in
    if Def.compare next carry_def <> 0
    then
      raise_s
        [%message
          "Fox.pmap_scan: the step changed the carry"
            ~before:(carry_def : Def.t)
            ~after:(next : Def.t)];
    let def = Def.pair carry_def (Def.map outputs ~f:(Scan_loop.prepend steps)) in
    let expr, bounds = prepare_checked ~replicas ~check_indices expr in
    if Map.exists expr.consts ~f:is_device
    then
      invalid_arg "Fox.pmap_scan: pass device values as inputs instead of capturing them";
    let captures = if steps = 0 then [] else Map.data expr.consts in
    let consts = lazy (replicate ~client ~transfers captures) in
    let module Donors = struct
      type t = int list [@@deriving compare, hash, sexp_of]
    end
    in
    let cache = Hashtbl.create (module Donors) in
    let compile donors =
      let main = Openxla.Builder.create "pmap_scan" in
      let values, valid =
        Scan_loop.lower
          main
          ~parameter:control_parameter
          ~steps
          ~carry:(Def.flatten carry_def)
          ~items:(Def.flatten items)
          ~outputs:(Def.flatten outputs)
          ~captures:(List.map captures ~f:Value.shape)
          ~step:(fun builder ->
            lower_body ~client ~print_hlo ~replicas builder expr ~bounds)
      in
      (* A valid initial carry says nothing about indices produced by later steps. Reduce
         validity across replicas once, after the last iteration. *)
      let ~outputs, ~out_shapes, ~check =
        Device_check.finish main ~replicas ~outputs:values ~shapes:(Def.flatten def) valid
      in
      let aliases =
        List.map donors ~f:(fun parameter ->
          if parameter >= Def.length carry_def
          then invalid_arg "Fox.pmap_scan: only the carry may be donated";
          { Openxla.Computation.parameter; output = parameter })
        |> Iarray.of_list
      in
      let computation =
        Openxla.Computation.tuple_iarray ~aliases (Iarray.of_list outputs)
      in
      if print_hlo
      then Openxla.Computation.to_hlo_text computation |> String.strip |> print_endline;
      Runtime.compile_replicated ~client ~dispatch ~out_shapes ~check ~donors computation
    in
    fun ~donors inputs ->
      let run = Hashtbl.find_or_add cache donors ~default:(fun () -> compile donors) in
      run ~transfers ~result ~inputs ~consts:(Lazy.force consts)
      |> unpack_replicas (module Out) ~def
  in
  per_replica
    (module In)
    ~name:"Fox.pmap_scan"
    ~local_devices
    ~donate:(fun (state, _) -> donate state)
    ~specialize
;;

module Private = struct
  let snapshot = Runtime.snapshot
  let with_buffer = Runtime.with_buffer
  let check_placement = Runtime.check_placement
  let scan_pair = scan_pair
end

let scan (type a) (module State : Treeable.S with type t = a) =
  scan_pair (module Treeable.Tuple2 (State) (Value))
;;

let foo x = Value.O.(x * (x + Value.of_float 3.))

let%expect_test "loss kernel diagnostics during HLO construction" =
  (* Building a CUDA computation does not require compiling it on a device. *)
  let show ~print_hlo ~width ~capability ~grouped =
    let target = cuda_target ~print_hlo ~capability in
    let builder = Openxla.Builder.create "diagnostic" in
    let shape : Shape.t = { dims = [: 2; 3; width :]; type_ = T Bfloat16 } in
    let logits = parameter builder ~index:0 ~name:"logits" shape in
    let expr =
      build_expr
        (module Value)
        (module Value.With_gradient)
        ~in_tree_def:(Value_tree.Def.leaf_of_shape shape)
        ~f:(fun x ->
          grad_and_value' ~x ~f:(fun x ->
            let indices =
              Value.indices [: 1; 2; 3; 4; 5; 6 :] |> Value.reshape ~dims:[: 2; 3; 1 :]
            in
            let log_p =
              if grouped
              then (
                let capped = Value.For_backend.soft_cap x ~limit:15. ~part:`Value in
                let x = Value.cast capped Float32 in
                let offsets =
                  Value.broadcast (Value.scalar_like x 1.) ~dims:[: 2; 1; width :]
                in
                Value.add x (Value.broadcast offsets ~dims:shape.dims)
                |> Value.log_softmax ~dim:(-1))
              else Value.For_backend.online_log_softmax x
            in
            Value.take_along_axis log_p ~dim:(-1) ~indices |> Value.sum))
      |> Expr.inline_consts ~f:Option.some
    in
    xla_subcomp
      ~target
      ~replicas:1
      ~aliases:[]
      expr
      [ logits ]
      ~const_ops:Expr.Var.Map.empty
      ~builder
      ~bounds:Bounds.empty
    |> ignore
  in
  let unavailable = lazy (failwith "unexpected query") in
  show ~grouped:false ~print_hlo:false ~width:4097 ~capability:unavailable;
  [%expect {| |}];
  let sm89 = lazy (Some { Openxla.Client.Cuda_capability.major = 8; minor = 9 }) in
  show ~grouped:false ~print_hlo:true ~width:4097 ~capability:sm89;
  [%expect
    {|
    (Fox_jit.lower (kernel sparse_loss) (capability (((major 8) (minor 9))))
     (decision
      (selected (rows 6) (width 4097) (block 4096) (labels 1) (offsets ())
       (cap ()) (reuse_logits false))))
    |}];
  show ~grouped:true ~print_hlo:true ~width:6144 ~capability:(lazy None);
  [%expect
    {|
    (Fox_jit.lower (kernel sparse_loss) (capability ())
     (decision
      (selected (rows 6) (width 6144) (block 4096) (labels 1)
       (offsets ((Grouped (rows_per_group 3)))) (cap (15)) (reuse_logits false))))
    |}];
  show ~grouped:false ~print_hlo:true ~width:65537 ~capability:(lazy None);
  [%expect
    {|
    (Fox_jit.lower (kernel sparse_loss) (capability ())
     (decision (separate (reason (Unsupported_class_axis (2 3 65537))))))
    (Fox_jit.lower (kernel online_log_softmax) (capability ())
     (decision (selected (rows 6) (width 65537))))
    |}]
;;

let%expect_test "jit'" =
  (* Suppresses noisy XLA log message *)
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  Staged.unstage (jit' ~print_hlo:true ~f:foo ()) (Value.of_float 2.)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      constant.1 = f64[] constant(3)
      add.1 = f64[] add(v_0.1, constant.1)
      multiply.1 = f64[] multiply(v_0.1, add.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    (Tensor 10 Float)
    |}];
  (* Two-argument function *)
  Staged.unstage
    (jit
       ~print_hlo:true
       (module Treeable.Tuple2 (Value) (Value))
       (module Value)
       ~f:(fun (a, b) -> Value.O.(Value.sin a * Value.cos b))
       ())
    (Value.of_float 2., Value.of_float 3.)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[], f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      sine.1 = f64[] sine(v_0.1)
      v_1.1 = f64[] parameter(1)
      cosine.1 = f64[] cosine(v_1.1)
      multiply.1 = f64[] multiply(sine.1, cosine.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    (Tensor -0.90019762973551742 Float)
    |}]
;;

let%expect_test "jit and matmul" =
  let a = Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] |> Value.of_tensor in
  let b = Tensor.of_list2_exn Float [ [ 5.; 6. ]; [ 7.; 8. ] ] |> Value.of_tensor in
  Staged.unstage
    (jit
       ~print_hlo:true
       (module Treeable.Tuple2 (Value) (Value))
       (module Value)
       ~f:(fun (a, b) -> Value.matmul a b)
       ())
    (a, b)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[2,2]{1,0}, f64[2,2]{1,0})->(f64[2,2]{1,0})}

    ENTRY xla_call.1 {
      v_0.1 = f64[2,2]{1,0} parameter(0)
      v_1.1 = f64[2,2]{1,0} parameter(1)
      dot.1 = f64[2,2]{1,0} dot(v_0.1, v_1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT tuple.1 = (f64[2,2]{1,0}) tuple(dot.1)
    }
    (Tensor ((19 22) (43 50)) (dims (2 2)) (type_ Float))
    |}]
;;

let%expect_test "jit and sum" =
  Staged.unstage
    (jit' ~print_hlo:true ~f:(fun x -> Value.sum x) ())
    (Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ]))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.2, entry_computation_layout={(f64[2,2]{1,0})->(f64[])}

    sum.1 {
      left.1 = f64[] parameter(0)
      right.1 = f64[] parameter(1)
      ROOT add.1 = f64[] add(left.1, right.1)
    }

    ENTRY xla_call.2 {
      v_0.1 = f64[2,2]{1,0} parameter(0)
      constant.1 = f64[] constant(0)
      reduce.1 = f64[] reduce(v_0.1, constant.1), dimensions={0,1}, to_apply=sum.1
      ROOT tuple.1 = (f64[]) tuple(reduce.1)
    }
    (Tensor 10 Float)
    |}]
;;

let%expect_test "jit and broadcast" =
  Staged.unstage
    (jit' ~print_hlo:true ~f:(fun x -> Value.broadcast x ~dims:[: 2; 2; 2 :]) ())
    (Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ]))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[2,2]{1,0})->(f64[2,2,2]{2,1,0})}

    ENTRY xla_call.1 {
      v_0.1 = f64[2,2]{1,0} parameter(0)
      broadcast.1 = f64[2,2,2]{2,1,0} broadcast(v_0.1), dimensions={1,2}
      ROOT tuple.1 = (f64[2,2,2]{2,1,0}) tuple(broadcast.1)
    }
    (Tensor (((1 2) (3 4)) ((1 2) (3 4))) (dims (2 2 2)) (type_ Float))
    |}]
;;

let%expect_test "jit caches the compiled executable per input structure" =
  let jitted = Staged.unstage (jit' ~print_hlo:true ~f:(fun x -> Value.O.(x * x)) ()) in
  (* The first call traces and compiles, printing the HLO. *)
  let a = jitted (Value.of_float 2.) in
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      multiply.1 = f64[] multiply(v_0.1, v_0.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    |}];
  (* A second call with the same input structure reuses the compiled executable - nothing
     is printed. *)
  let b = jitted (Value.of_float 5.) in
  [%expect {| |}];
  (* A different input structure is a separate cache entry, so it compiles again. *)
  let c = jitted (Value.of_tensor (Tensor.of_list Float [ 1.; 2. ])) in
  [%expect
    {|
    HloModule xla_call.1, input_output_alias={ {0}: (0, {}, may-alias) }, entry_computation_layout={(f64[2]{0})->(f64[2]{0})}

    ENTRY xla_call.1 {
      v_0.1 = f64[2]{0} parameter(0)
      multiply.1 = f64[2]{0} multiply(v_0.1, v_0.1)
      ROOT tuple.1 = (f64[2]{0}) tuple(multiply.1)
    }
    |}];
  print_s [%message (a : Value.t) (b : Value.t) (c : Value.t)];
  [%expect
    {|
    ((a (Tensor 4 Float)) (b (Tensor 25 Float))
     (c (Tensor (1 4) (dims (2)) (type_ Float))))
    |}]
;;

let%expect_test "small captured constants do not require runtime parameters" =
  Staged.unstage
    (jit'
       ~print_hlo:true
       ~f:(fun x -> Value.O.((x * Value.of_float 3.) + Value.of_float 5.))
       ())
    (Value.of_float 2.)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      constant.2 = f64[] constant(3)
      multiply.1 = f64[] multiply(v_0.1, constant.2)
      constant.3 = f64[] constant(5)
      add.1 = f64[] add(multiply.1, constant.3)
      ROOT tuple.1 = (f64[]) tuple(add.1)
    }
    (Tensor 11 Float)
    |}]
;;

let%expect_test "explicit retracing reads a changing capture and reuses the executable" =
  let c = ref 3. in
  let jitted =
    Staged.unstage
      (jit'
         ~retrace:true
         ~print_hlo:true
         ~f:(fun x -> Value.O.(x * Value.of_float !c))
         ())
  in
  (* The first call compiles (HLO printed), feeding the current constant as a parameter. *)
  let r1 = jitted (Value.of_float 2.) in
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[], f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      c_0.1 = f64[] parameter(1)
      multiply.1 = f64[] multiply(v_0.1, c_0.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    |}];
  (* The captured constant changes, but the structure does not: the executable is reused
     (no HLO) and the new value is fed in - so r1 uses 3 (= 6) and r2 uses 10 (= 20). *)
  c := 10.;
  let r2 = jitted (Value.of_float 2.) in
  [%expect {| |}];
  print_s [%message (r1 : Value.t) (r2 : Value.t)];
  [%expect {| ((r1 (Tensor 6 Float)) (r2 (Tensor 20 Float))) |}]
;;

let%expect_test "explicit retracing feeds each call's own constants in order" =
  let c1 = ref 3.
  and c2 = ref 5. in
  let jitted =
    Staged.unstage
      (jit'
         ~retrace:true
         ~f:(fun x -> Value.O.((x * Value.of_float !c1) + Value.of_float !c2))
         ())
  in
  let r1 = jitted (Value.of_float 2.) in
  c1 := 10.;
  c2 := 100.;
  (* The reused executable is fed [c1 = 10], [c2 = 100] in the right slots: 2*10 + 100 =
     120 (a swapped order would give 2*100 + 10 = 210). *)
  let r2 = jitted (Value.of_float 2.) in
  print_s [%message (r1 : Value.t) (r2 : Value.t)];
  [%expect {| ((r1 (Tensor 11 Float)) (r2 (Tensor 120 Float))) |}]
;;

let%expect_test "frozen attention needs no cuDNN tangent or pullback" =
  (* Build CUDA HLO on the CPU. Only the head is differentiated, even when the encoder
     uses the same initial data. *)
  let show ~mode ~time ~encode =
    let shape : Shape.t = { dims = [: 1; time; 1; 64 :]; type_ = T Bfloat16 } in
    let expr =
      build_expr
        (module Value)
        (module Value)
        ~in_tree_def:(Value_tree.Def.leaf_of_shape shape)
        ~f:(fun x ->
          let f head = Value.mul head (encode ~features:x ~head) in
          match mode with
          | `Reverse -> grad' ~x ~f:(fun head -> Value.sum (f head))
          | `Linearize ->
            let _, push = linearize' ~primals:x ~f in
            push x)
      |> Expr.inline_consts ~f:Option.some
    in
    let builder = Openxla.Builder.create "head_gradient" in
    let input = parameter builder ~index:0 ~name:"x" shape in
    let ~computation:_, ~out_shapes, ~check =
      xla_subcomp
        ~target:(cuda_target ~print_hlo:false ~capability:(lazy None))
        ~replicas:1
        ~aliases:[]
        expr
        [ input ]
        ~const_ops:Expr.Var.Map.empty
        ~builder
        ~bounds:Bounds.empty
    in
    let calls =
      List.count expr.equations ~f:(fun { op; var = _ } ->
        match op with
        | Fused_attention _ | Fused_grouped_attention _ -> true
        | _ -> false)
    in
    let head = (List.hd_exn out_shapes).dims in
    let capacity = Option.is_some check in
    print_s [%message (calls : int) (head : int iarray) (capacity : bool)]
  in
  let group ?documents ~key features =
    Value.For_backend.fused_grouped_attention
      { inputs = { query = features; key; value = features }
      ; documents
      ; window = None
      ; pass = Forward
      }
  in
  let group_frozen ~features ~head:_ = group ~key:features features in
  let packed ~features ~head:_ =
    let qkv =
      Value.reshape features ~dims:[: 1; 4; 1; 1; 64 :]
      |> Value.broadcast ~dims:[: 1; 4; 3; 1; 64 :]
    in
    Value.For_backend.fused_attention
      qkv
      ~seed:(Value.of_i64 #0L)
      ~rate:0.
      ~window:None
      ~pass:`Forward
  in
  show ~mode:`Reverse ~time:1 ~encode:group_frozen;
  [%expect {| ((calls 1) (head (1 1 1 64)) (capacity false)) |}];
  show ~mode:`Linearize ~time:1 ~encode:group_frozen;
  [%expect {| ((calls 1) (head (1 1 1 64)) (capacity false)) |}];
  show ~mode:`Reverse ~time:4 ~encode:packed;
  [%expect {| ((calls 1) (head (1 4 1 64)) (capacity false)) |}];
  show ~mode:`Linearize ~time:4 ~encode:packed;
  [%expect {| ((calls 1) (head (1 4 1 64)) (capacity false)) |}];
  show ~mode:`Reverse ~time:4 ~encode:(fun ~features ~head:_ ->
    let starts =
      Value.of_tensor (Tensor.of_lit Bool false) |> Value.broadcast ~dims:[: 1; 4 :]
    in
    group ~documents:{ starts; slots_per_row = 2 } ~key:(Value.neg features) features);
  [%expect {| ((calls 1) (head (1 4 1 64)) (capacity true)) |}];
  show ~mode:`Reverse ~time:4 ~encode:(fun ~features ~head -> group ~key:head features);
  [%expect {| ((calls 2) (head (1 4 1 64)) (capacity false)) |}]
;;

let%expect_test "device checks follow the chosen branch, every iteration and every \
                 replica"
  =
  let module X = Openxla.Op in
  let client = Openxla.Client.cpus ~count:2 in
  let scalar : Shape.t = { type_ = T Int64; dims = [::] } in
  let setup ~steps ~indices =
    let main = Openxla.Builder.create "check" in
    let init = X.scalar_s64 main #0L in
    let inputs = control_parameter main ~index:0 (Scan_loop.prepend steps scalar) in
    (* Only the negative branch has a capacity limit. -2 succeeds there and 0 succeeds in
       the opposite branch. An untaken arm must never cause an error. *)
    let step body ~arguments ~captures:_ =
      let item = List.nth_exn arguments 1 in
      let arm name f : Control.branch =
        let builder = Openxla.Builder.create name in
        let x = control_parameter builder ~index:0 scalar in
        { builder; operands = [ item ]; outputs = [ x ]; valid = f builder x }
      in
      let ~outputs, ~valid =
        Control.conditional
          ~predicate:(X.lt item (X.scalar_s64 body #0L))
          ~on_true:
            (arm "packed" (fun b x ->
               Some
                 (Device_check.capacity
                    ~overflow:(X.ne x (X.scalar_s64 b (I64.of_int (-2)))))))
          ~on_false:
            (arm "ordinary" (fun b x ->
               if indices
               then Some (Device_check.indices (X.eq x (X.scalar_s64 b #0L)))
               else None))
      in
      outputs, valid
    in
    let outputs, valid =
      Scan_loop.lower
        ~arguments:[ init; inputs ]
        main
        ~parameter:control_parameter
        ~steps
        ~carry:[ scalar ]
        ~items:[ scalar ]
        ~outputs:[]
        ~captures:[]
        ~step
    in
    let ~outputs, ~out_shapes, ~check =
      Device_check.finish main ~replicas:2 ~outputs ~shapes:[ scalar ] valid
    in
    let run =
      Runtime.compile_replicated
        ~client
        ~dispatch:`Async
        ~out_shapes
        ~check
        ~donors:[]
        (Openxla.Computation.tuple_iarray (Iarray.of_list outputs))
    in
    fun ~result ~left ~right ->
      let transfers = Transfers.create () in
      let outcome =
        Or_error.try_with (fun () ->
          run
            ~transfers
            ~result
            ~inputs:[: [ Value.indices left ]; [ Value.indices right ] :]
            ~consts:[: []; [] :]
          |> Iarray.iter ~f:(List.iter ~f:release))
      in
      print_s
        [%message
          (outcome : unit Or_error.t)
            ~downloads:(Transfers.downloads transfers : int)
            ~elements:(Transfers.downloaded_elements transfers : int)]
  in
  let ok = [: 0; -2; 0 :] in
  let overflow = [: 0; -1; 0 :] in
  let invalid = [: 0; 1; 0 :] in
  let capacity = setup ~steps:3 ~indices:false ~result:`Device in
  capacity ~left:ok ~right:invalid;
  [%expect {| ((outcome (Ok ())) (downloads 1) (elements 1)) |}];
  capacity ~left:ok ~right:overflow;
  [%expect
    {|
    ((outcome
      (Error (Invalid_argument "Fox: primitive exceeded its declared capacity")))
     (downloads 1) (elements 1))
    |}];
  let both = setup ~steps:3 ~indices:true in
  let mixed = both ~result:`Device in
  mixed ~left:ok ~right:invalid;
  [%expect
    {|
    ((outcome (Error (Invalid_argument "Fox: index out of bounds")))
     (downloads 1) (elements 2))
    |}];
  mixed ~left:overflow ~right:ok;
  [%expect
    {|
    ((outcome
      (Error (Invalid_argument "Fox: primitive exceeded its declared capacity")))
     (downloads 1) (elements 2))
    |}];
  mixed ~left:invalid ~right:overflow;
  [%expect
    {|
    ((outcome
      (Error
       (Invalid_argument
        "Fox: index out of bounds and primitive exceeded its declared capacity")))
     (downloads 1) (elements 2))
    |}];
  mixed ~left:ok ~right:ok;
  [%expect {| ((outcome (Ok ())) (downloads 1) (elements 2)) |}];
  both ~result:`Host ~left:ok ~right:overflow;
  [%expect
    {|
    ((outcome
      (Error (Invalid_argument "Fox: primitive exceeded its declared capacity")))
     (downloads 1) (elements 2))
    |}];
  both ~result:`Host ~left:ok ~right:ok;
  [%expect {| ((outcome (Ok ())) (downloads 3) (elements 4)) |}];
  setup ~steps:0 ~indices:true ~result:`Device ~left:[::] ~right:[::];
  [%expect {| ((outcome (Ok ())) (downloads 0) (elements 0)) |}];
  Openxla.Client.shutdown client
;;

let%expect_test "a mandatory check survives combining flags from the same computation" =
  let module X = Openxla.Op in
  let main = Openxla.Builder.create "combined" in
  let scalar : Shape.t = { type_ = T Bool; dims = [::] } in
  let valid = control_parameter main ~index:0 scalar in
  let overflow = control_parameter main ~index:1 scalar in
  let flags =
    Device_check.all main [ Device_check.indices valid; Device_check.capacity ~overflow ]
  in
  let batch = { scalar with dims = [: 1024 :] } in
  let expanded = X.broadcast_in_dim_iarray valid ~dims:batch.dims ~axes:[::] in
  let ~outputs, ~out_shapes, ~check =
    Device_check.finish
      main
      ~replicas:1
      ~outputs:[ valid; expanded ]
      ~shapes:[ scalar; batch ]
      flags
  in
  let run =
    Runtime.compile
      ~dispatch:`Async
      ~out_shapes
      ~check
      ~donors:[]
      (Openxla.Computation.tuple_iarray (Iarray.of_list outputs))
  in
  let show ~result ~valid ~overflow =
    let transfers = Transfers.create () in
    let value x = Value.of_tensor (Tensor.of_lit Bool x) in
    let outcome =
      Or_error.try_with (fun () ->
        run ~transfers ~result [ value valid; value overflow ] [] |> List.iter ~f:release)
    in
    print_s
      [%message
        (outcome : unit Or_error.t)
          ~downloads:(Transfers.downloads transfers : int)
          ~elements:(Transfers.downloaded_elements transfers : int)]
  in
  show ~result:`Device ~valid:true ~overflow:true;
  [%expect
    {|
    ((outcome
      (Error (Invalid_argument "Fox: primitive exceeded its declared capacity")))
     (downloads 1) (elements 2))
    |}];
  show ~result:`Device ~valid:false ~overflow:false;
  [%expect
    {|
    ((outcome (Error (Invalid_argument "Fox: index out of bounds")))
     (downloads 1) (elements 2))
    |}];
  show ~result:`Device ~valid:true ~overflow:false;
  [%expect {| ((outcome (Ok ())) (downloads 1) (elements 2)) |}];
  show ~result:`Host ~valid:false ~overflow:false;
  [%expect
    {|
    ((outcome (Error (Invalid_argument "Fox: index out of bounds")))
     (downloads 1) (elements 2))
    |}];
  show ~result:`Host ~valid:true ~overflow:false;
  [%expect {| ((outcome (Ok ())) (downloads 3) (elements 1027)) |}]
;;

let%expect_test "device checks require scalar predicate inputs" =
  let module X = Openxla.Op in
  let b = Openxla.Builder.create "flags" in
  let yes = X.scalar_pred b true in
  let vector = X.reshape_iarray yes [: 1 :] in
  let show f =
    let result = Or_error.try_with (fun () -> ignore (f () : Device_check.t)) in
    print_s [%sexp (result : unit Or_error.t)]
  in
  show (fun () -> Device_check.indices vector);
  [%expect
    {|
    (Error
     ("Device_check requires a scalar predicate" (name indices) (shape pred[1])))
    |}];
  show (fun () -> Device_check.capacity ~overflow:(X.scalar_s64 b #0L));
  [%expect
    {|
    (Error
     ("Device_check requires a scalar predicate" (name capacity) (shape s64[])))
    |}]
;;
