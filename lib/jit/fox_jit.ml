open! Core
open! Ox_kernel
open! Fox_core
module Transfers = Runtime.Transfers

let device_put = Runtime.device_put
let is_device = Runtime.is_device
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

(* Forward a possible input buffer along shape-preserving elementwise operations.
   Requiring one consumer per step prevents two outputs claiming the same buffer and
   avoids forcing copies when another branch still needs the original data. *)
let infer_aliases ~donate_captures (expr : _ Expr.t) =
  let uses = Hashtbl.create (module Expr.Var) in
  let count = function
    | Expr.Atom.Var var -> Hashtbl.incr uses var
    | Value _ -> ()
  in
  List.iter expr.equations ~f:(fun { op; _ } ->
    match op with
    | Binary (_, Var x, Var y) when Expr.Var.equal x y ->
      (* For example, [x * x] reads the same element twice in one operation. *)
      Hashtbl.incr uses x
    | _ -> List.iter (Op.to_list op) ~f:count);
  let outputs = Nonempty_list.to_list expr.return_vals in
  List.iter outputs ~f:count;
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
    match op with
    | Unary _ | Binary _ | Select _ ->
      List.find_map (Op.to_list op) ~f:(function
        | Var input when Shape.equal input.shape var.shape -> Hashtbl.find donors input
        | _ -> None)
      |> Option.iter ~f:(offer var)
    | Argsort _
    | Axis_index
    | Psum _
    | Pmean _
    | All_gather _
    | Psum_scatter _
    | Online_log_softmax _
    | Fused_attention _
    | Fused_layer_norm _
    | Ragged_dot _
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
    | Scatter_add _ -> ());
  List.filter_mapi outputs ~f:(fun output -> function
    | Value _ -> None
    | Var var ->
      Option.map (Hashtbl.find donors var) ~f:(fun parameter ->
        { Openxla.Computation.parameter; output }))
;;

(* A limit [n] proves that every element lies in [0, n). Runtime inputs have no
   static limit, even if the values on the first invocation happen to fit. *)
let known_index_limits ~replicas ~literal =
  (* Argsort and argmax produce indices into their input axis. Even a one-element slice
     can contain any index from that original range. *)
  let limits = Hashtbl.create (module Expr.Var) in
  let lookup (atom : Value.t Expr.Atom.t) =
    match atom with
    | Var var -> Hashtbl.find limits var
    | Value v -> literal v
  in
  let record ~var (op : Value.t Expr.Atom.t Op.t) =
    let limit =
      match op with
      | Axis_index -> Some replicas
      | Argsort { value; dim; descending = _ } | Argmax { value; dim; keep_dims = _ } ->
        let dims = Expr.Atom.dims value in
        let axis = Op.normalize_dim dims dim |> ok_exn in
        Some dims.:(axis)
      | Slice { value; dim = _; start = _; stop = _ }
      | Reshape { value; dims = _ }
      | Broadcast { value; dims = _ }
      | Permute { value; axes = _ }
      | Transpose value
      | Take_along_axis { value; indices = _; dim = _ }
      | Gather { value; indices = _; dim = _ } -> lookup value
      | Concat { values = first :: rest; dim = _ } ->
        List.fold rest ~init:(lookup first) ~f:(fun n v ->
          Option.map2 n (lookup v) ~f:Int.max)
      | _ -> None
    in
    Option.iter limit ~f:(fun n -> Hashtbl.set limits ~key:var ~data:n)
  in
  ~lookup, ~record
;;

(* The same IDs may occur in a gather and its transpose. Check them once against the
   smallest axis size, including on cache hits. *)
let gather_index_bounds ~replicas (expr : Value.t Expr.t) =
  let ~lookup, ~record = known_index_limits ~replicas ~literal:(Fn.const None) in
  let add bounds indices size =
    match (indices : Value.t Expr.Atom.t) with
    | Var var ->
      (match lookup indices with
       | Some limit when limit <= size -> bounds
       | _ ->
         Map.update bounds var ~f:(function
           | None -> size
           | Some n -> Int.min size n))
    | Value value ->
      Tensor.check_indices_exn (Value.to_tensor_exn value) ~size;
      bounds
  in
  List.fold expr.equations ~init:Expr.Var.Map.empty ~f:(fun bounds { op; var } ->
    record ~var op;
    match Op.index_bound op ~dims:Expr.Atom.dims with
    | Some (indices, size) -> add bounds indices size
    | None -> bounds)
;;

let index_bounds ~replicas ~check_indices expr =
  match check_indices with
  | true -> gather_index_bounds ~replicas expr
  | false -> Expr.Var.Map.empty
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
    match Shape.type_ shape with
    | T Int64 -> maxima
    | _ ->
      (* A NaN anywhere on the axis takes precedence over finite maxima. *)
      let nan = X.ne value value in
      let any_nan = X.reduce_any_iarray nan ~axes ~keep_dims:true |> expand in
      X.select ~mask:any_nan ~on_true:nan ~on_false:maxima
  in
  let sentinel =
    X.scalar_s64 builder (I64.of_int dims.:(dim))
    |> X.broadcast_in_dim_iarray ~dims ~axes:[::]
  in
  X.select ~mask ~on_true:(iota builder ~dims ~axis:dim) ~on_false:sentinel
  |> X.reduce_min_iarray ~axes ~keep_dims
;;

let is_cuda = function
  | Some client -> String.Caseless.equal (Openxla.Client.platform_name client) "cuda"
  | None -> false
;;

let fused_attention qkv ~seed ~rate ~pass =
  let module A = Openxla.Op.Cudnn_attention in
  let dropout = Option.some_if Float.(rate > 0.) (~rate, ~seed) in
  let call = A.forward ?dropout qkv in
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

let lower ~cuda ~replicas (expr : Value.t Expr.t) arguments ~const_ops ~builder ~bounds =
  let { Expr.parameters; equations; return_vals; _ } = expr in
  let env =
    List.zip_exn parameters arguments
    |> Expr.Var.Map.of_alist_exn
    |> Map.merge_disjoint_exn const_ops
  in
  let literals = ref Value.On_id.Map.empty in
  (* XLA can use CUB's stable radix sort for byte keys paired with Int64 positions. Limit
     this to long vectors, where the conversion pays for itself. *)
  let sort_keys (op : Value.t Expr.Atom.t Op.t) =
    match op with
    | Argsort { value; dim = _; descending = _ } when cuda ->
      (match Expr.Atom.shape value with
       | { type_ = T Int64; dims = [: n :] } when n >= 1024 -> Some value
       | _ -> None)
    | _ -> None
  in
  let narrow_sorts =
    cuda
    && List.exists equations ~f:(fun { op; var = _ } -> Option.is_some (sort_keys op))
  in
  let ~lookup, ~record =
    known_index_limits ~replicas ~literal:(fun value ->
      Option.bind (Map.find !literals value) ~f:(fun (~literal:_, ~limit) -> limit))
  in
  let read_atom (atom : Value.t Expr.Atom.t) ~env =
    match atom with
    | Var var -> Map.find_exn env var
    | Value value ->
      (match Map.find !literals value with
       | Some (~literal, ~limit:_) -> literal
       | None ->
         (* The proof and XLA literal must use the same private snapshot, even when the
            caller retains a mutable alias to an embedded tensor. *)
         let snapshot, maximum =
           if narrow_sorts then Runtime.snapshot_indices value else value, None
         in
         let tensor = Value.to_tensor_exn snapshot in
         let limit = Option.map maximum ~f:Int.succ in
         let literal = constant builder tensor, Tensor.shape tensor in
         literals := Map.add_exn !literals ~key:value ~data:(~literal, ~limit);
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
    match Shape.type_ shape with
    | T Int64 -> result
    (* CUDA extrema propagate NaNs without an extra validity reduction. *)
    | _ when cuda -> result
    | _ ->
      let valid = Openxla.Op.reduce_all_iarray (not_nan value) ~axes ~keep_dims in
      propagate_nan var ~valid result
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
  (* Constant folding also sees through broadcasts and other operations on literals. *)
  let constants = Hash_set.create (module Expr.Var) in
  let divisors = Hash_set.create (module Expr.Var) in
  let permutations = Hash_set.create (module Expr.Var) in
  List.iter equations ~f:(fun { op; var } ->
    match op with
    | Binary (Div, _, Var var) -> Hash_set.add divisors var
    (* A rank-one argsort covers the full flattened range. Reshaping preserves that
       property. A slice or a batched sort need not cover the range. *)
    | Argsort _ when cuda && Iarray.length (Expr.Var.dims var) = 1 ->
      Hash_set.add permutations var
    | Reshape { value = Var source; dims = _ }
      when cuda && Hash_set.mem permutations source -> Hash_set.add permutations var
    | _ -> ());
  let is_constant (atom : Value.t Expr.Atom.t) =
    match atom with
    | Value _ -> true
    | Var var -> Hash_set.mem constants var
  in
  let env =
    Sparse_pullback.fold ~cuda expr ~read:read_atom ~init:env ~f:(fun env { var; op } ->
      let constant =
        match op with
        | Axis_index -> false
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
        | Scatter_add { indices = Var indices; value = _; dim = _; size = _ } ->
          Hash_set.mem permutations indices
        | _ -> false
      in
      let original = op in
      let op = Op.map op ~f:(read_operand ~env var) in
      if narrow_sorts then record ~var original;
      let xla_op =
        match op with
        | Axis_index ->
          if replicas = 1
          then Openxla.Op.scalar_s64 builder #0L
          else Openxla.Op.replica_id builder
        | (Psum (x, _) | Pmean (x, _)) when replicas = 1 -> x
        | Psum (x, _) -> Openxla.Op.all_reduce_sum x
        | Pmean (x, _) ->
          (* The global replica count is known at compile time. Avoid a second rendezvous
             to sum ones, and preserve division as for [Value.div]. *)
          let count =
            scalar var (F64.of_int replicas) |> Openxla.Op.optimization_barrier
          in
          Openxla.Op.div (Openxla.Op.all_reduce_sum x) count
        | (All_gather { replicas = expected; _ } | Psum_scatter { replicas = expected; _ })
          when expected <> replicas ->
          raise_s
            [%message
              "Unexpected replica count" (expected : int) ~actual:(replicas : int)]
        | All_gather { value = x, shape; replicas } ->
          let dims = Iarray.append [: 1 :] (Shape.dims shape) in
          let row = Openxla.Op.reshape_iarray x dims in
          if replicas = 1 then row else Openxla.Op.all_gather row ~axis:0 ~replicas
        | Psum_scatter { value = x, _; replicas } ->
          let row =
            if replicas = 1 then x else Openxla.Op.reduce_scatter_sum x ~axis:0 ~replicas
          in
          Openxla.Op.reshape_iarray row (Expr.Var.dims var)
        | Cast ((value, shape), T Int64) ->
          (match Shape.type_ shape with
           | T Bool | T Int64 -> Openxla.Op.convert value S64
           | _ -> saturated_int64 builder value shape)
        | Online_log_softmax (input, _) ->
          if not cuda then invalid_arg "Fox.online_log_softmax: requires a CUDA jit";
          Online_log_softmax.lower input
        | Fused_attention { qkv = qkv, _; seed = seed, _; rate; pass } ->
          if not cuda then invalid_arg "Fox.fused_attention: requires a CUDA jit";
          fused_attention qkv ~seed ~rate ~pass
        | Fused_layer_norm { input = input, _; weight = weight, _; eps; pass } ->
          if not cuda then invalid_arg "Fox.fused_layer_norm: requires a CUDA jit";
          Layer_norm_kernel.lower
            builder
            input
            ~weight
            ~eps
            ~pass:(Operators_intf.Layer_norm.map pass ~f:fst)
        | Random_bits { key = key, _; dims } -> random_bits builder ~key ~dims
        | Ragged_dot { lhs = lhs, _; rhs = rhs, _; ids = ids, _; groups; mode } ->
          if not cuda then invalid_arg "Fox.ragged_dot: requires a CUDA jit";
          let module R = Openxla.Op.Ragged_dot in
          let partition = R.of_ids builder ~groups ids in
          (match mode with
           | `Matmul -> R.matmul partition ~lhs ~rhs
           | `Matmul_transposed -> R.matmul_transposed partition ~lhs ~rhs
           | `Outer_sum -> R.outer_sum partition ~lhs ~rhs)
        | Argsort { value = value, _; dim; descending } ->
          let keys =
            match Option.bind (sort_keys original) ~f:lookup with
            | Some limit when limit <= 256 -> Openxla.Op.convert value U8
            | _ -> value
          in
          Openxla.Op.argsort keys ~axis:dim ~descending
        | Cast ((value, _), type_) -> Openxla.Op.convert value (element_type type_)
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
          in
          f a
        | Binary (kind, (a, _), (b, _)) ->
          let extremum result =
            match (Expr.Var.shape var).type_ with
            | T Int64 -> result
            | _ ->
              propagate_nan var ~valid:(Openxla.Op.bit_and (not_nan a) (not_nan b)) result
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
          (match Shape.type_ lhs, out_type with
           | T Bfloat16, Some (T Float32) -> Openxla.Op.matmul_f32 ~precision a b
           | T Bfloat16, _ ->
             (* CUDA matrix GEMMs accumulate in Float32 and can round directly into the
                destination. A separate convert can materialize an entire Float32
                activation. Keep the explicit accumulator for vectors, batches and CPU. *)
             let matrix shape = Iarray.length (Shape.dims shape) = 2 in
             if cuda && matrix lhs && matrix rhs
             then Openxla.Op.matmul ~precision a b
             else Openxla.Op.convert (Openxla.Op.matmul_f32 ~precision a b) BF16
           | _ -> Openxla.Op.matmul ~precision a b)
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
        | Gather { value = value, _; dim; indices } ->
          let vector, _ = index_vector indices in
          let slices = Openxla.Op.index_select value ~axis:dim ~indices:vector in
          Openxla.Op.reshape_iarray slices (Expr.Var.dims var)
        | Scatter_add { value = updates, _; dim; indices; size } ->
          let dims = Expr.Var.dims var in
          let dim = Op.normalize_dim dims dim |> ok_exn in
          let vector, length = index_vector indices in
          let updates = Openxla.Op.reshape_iarray updates (Iarray.set dims dim length) in
          (match dims with
           (* Inverting a permutation adds a kernel. In a CUDA sweep from 1 to 2,048
              columns the gain was consistent for wide rows. *)
           | [: rows; width :]
             when permutation && dim = 0 && rows = length && length > 0 && width >= 256 ->
             let least =
               match Type.Packed.float_exn (Expr.Var.shape var).type_ with
               | Float -> #0x1p-1074
               | Float32 | Bfloat16 -> #0x1p-126
             in
             restore_rows builder ~length ~order:vector ~least:(scalar var least) updates
           | _ ->
             (* XLA gathers clamp, while XLA scatters discard out-of-range updates. Clamp
                before scattering to make the operations adjoints. *)
             let clamped =
               match length with
               | 0 -> vector
               | _ -> clamp_indices builder ~dims:[: length :] ~size vector
             in
             let zeros =
               Openxla.Op.broadcast_in_dim_iarray (scalar var #0.0) ~dims ~axes:[::]
             in
             Openxla.Op.index_add zeros ~axis:dim ~indices:clamped ~updates)
      in
      let shape = Op.map op ~f:snd |> Op.infer_shape_exn in
      Map.add_exn env ~key:var ~data:(xla_op, shape))
  in
  let ops, shapes =
    Nonempty_list.map return_vals ~f:(fun atom -> read_atom atom ~env)
    |> Nonempty_list.to_list
    |> List.unzip
  in
  ops, shapes, indices_valid ~builder ~env bounds
;;

(* Every process must either continue or raise. Checking just the local flag would leave a
   peer blocked in the next collective after a bad index on this rank. *)
let all_valid builder ~replicas valid =
  if replicas = 1
  then valid
  else
    let module X = Openxla.Op in
    let zero = X.scalar_s64 builder #0L in
    let error = X.select ~mask:valid ~on_true:zero ~on_false:(X.scalar_s64 builder #1L) in
    X.eq (X.all_reduce_sum error) zero
;;

let xla_subcomp ~cuda ~replicas ~aliases expr arguments ~const_ops ~builder ~bounds =
  let ops, shapes, valid =
    lower ~cuda ~replicas expr arguments ~const_ops ~builder ~bounds
  in
  let ops, shapes =
    match valid with
    | None -> ops, shapes
    | Some valid ->
      ( ops @ [ all_valid builder ~replicas valid ]
      , shapes @ [ { Shape.dims = [::]; type_ = T Bool } ] )
  in
  let aliases = Iarray.Local.of_list aliases in
  Openxla.Computation.tuple_iarray ~aliases (Iarray.Local.of_list ops), shapes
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

module Scalar_inputs = struct
  type group =
    { type_ : Type.Packed.t
    ; positions : int list
    }
  [@@deriving compare, hash, sexp_of]

  let matches type_ (shape : Shape.t) =
    Iarray.is_empty shape.dims && Type.Packed.equal type_ shape.type_
  ;;

  let candidates ~pack_scalars parameters =
    match pack_scalars with
    | false -> []
    | true ->
      List.filter
        Type.Packed.[ T Float32; T Float; T Bfloat16 ]
        ~f:(fun type_ ->
          List.count parameters ~f:(fun var -> matches type_ (Expr.Var.shape var)) >= 2)
  ;;

  let group type_ = function
    | [] | [ _ ] -> None
    | positions -> Some { type_; positions }
  ;;

  (* Leave resident scalars and donors at their own physical positions. *)
  let select candidates inputs ~donors =
    List.filter_map candidates ~f:(fun type_ ->
      let positions =
        List.filter_mapi inputs ~f:(fun i value ->
          Option.some_if
            (matches type_ (Value.shape value)
             && (not (is_device value))
             && not (List.mem donors i ~equal:Int.equal))
            i)
      in
      group type_ positions)
  ;;

  (* All replicas share the same parameter layout. A scalar on any local device keeps its
     column out of the host vectors on every replica. *)
  let select_replicated candidates inputs ~donors =
    let packed = select candidates inputs.:(0) ~donors in
    if List.is_empty packed || Iarray.length inputs = 1
    then packed
    else (
      let other_rows =
        Iarray.init
          (Iarray.length inputs - 1)
          ~f:(fun i -> Iarray.of_list inputs.:(i + 1))
      in
      List.filter_map packed ~f:(fun { type_; positions } ->
        List.filter positions ~f:(fun i ->
          Iarray.for_all other_rows ~f:(fun row -> not (is_device row.:(i))))
        |> group type_))
  ;;

  let vector type_ indices inputs =
    let dims = [: Iarray.length indices :] in
    let get i = inputs.:(indices.:(i)) in
    match Type.Packed.float_exn type_ with
    | Float32 ->
      Tensor.Typed.F32.init_flat ~dims ~f:(fun i -> Value.to_f32_exn (get i))
      |> Value.of_typed_tensor
    | Float ->
      Tensor.Typed.F64.init_flat ~dims ~f:(fun i -> Value.to_f64_exn (get i))
      |> Value.of_typed_tensor
    | Bfloat16 ->
      Tensor.Typed.init Bfloat16 ~dims ~f:(fun i -> Value.to_bfloat16_exn (get i.:(0)))
      |> Value.of_typed_tensor
  ;;

  (* Physical parameters are vectors, remaining inputs in their original order, then
     captures. Only the boundary changes. The trace and its aliases use logical indices. *)
  let lower builder (parameters : Expr.Var.t list) packed =
    let count = List.length parameters in
    let slices = Array.create ~len:count None in
    let vectors =
      List.mapi packed ~f:(fun index { type_; positions } ->
        let indices = Iarray.of_list positions in
        let shape = { Shape.dims = [: Iarray.length indices :]; type_ } in
        let name = "scalars_" ^ Int.to_string index in
        let packed, _ = parameter builder ~index ~name shape in
        Iarray.iteri indices ~f:(fun offset i ->
          let element =
            Openxla.Op.slice_iarray packed ~starts:[: offset :] ~limits:[: offset + 1 :]
          in
          slices.(i) <- Some (Openxla.Op.reshape_iarray element [::]));
        vector type_ indices)
    in
    let positions = Array.create ~len:count None in
    let next = ref (List.length vectors) in
    let arguments =
      List.mapi parameters ~f:(fun i { name; shape } ->
        match slices.(i) with
        | Some scalar -> scalar, shape
        | None ->
          let index = !next in
          Int.incr next;
          positions.(i) <- Some index;
          parameter builder ~index ~name shape)
    in
    (* Packed scalars cannot be alias candidates. Captures shift by the net number of
       parameters removed. *)
    let removed = count - !next in
    let physical i = if i >= count then i - removed else Option.value_exn positions.(i) in
    let pack =
      match vectors with
      | [] -> Fn.id
      | _ ->
        fun inputs ->
          let values = Iarray.of_list inputs in
          List.map vectors ~f:(fun make -> make values)
          @ List.filteri inputs ~f:(fun i _ -> Option.is_some positions.(i))
    in
    ~arguments, ~physical, ~pack
  ;;
end

let build_computation
  ?client
  ?(print_hlo = false)
  ?(donate_captures = true)
  ?(packed = [])
  ~replicas
  ~donors
  ~bounds
  (expr : Value.t Expr.t)
  =
  (* A fresh builder per compilation. An XLA builder records its first error and replays
     it from every subsequent [build], so a single process-global builder would let one
     failed compilation poison every later (even unrelated, valid) one. *)
  let builder = Openxla.Builder.create "xla_call" in
  let ~arguments, ~physical, ~pack = Scalar_inputs.lower builder expr.parameters packed in
  (* Remaining captures follow the inputs. Explicit retracing and [xla_callable] keep all
     captures here so the same executable accepts new values. *)
  let num_params = List.length expr.parameters in
  let const_ops =
    Map.to_alist expr.consts
    |> List.mapi ~f:(fun i (var, _value) ->
      ( var
      , parameter
          builder
          ~index:(physical (num_params + i))
          ~name:(Expr.Var.name var)
          (Expr.Var.shape var) ))
    |> Expr.Var.Map.of_alist_exn
  in
  let aliases =
    aliases_with_donors ~donate_captures expr donors
    |> List.map ~f:(fun alias -> { alias with parameter = physical alias.parameter })
  in
  let computation, out_shapes =
    xla_subcomp
      ~cuda:(is_cuda client)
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
  ~computation, ~out_shapes, ~donors:(List.map donors ~f:physical), ~pack
;;

let compile ?client ?print_hlo ?donate_captures ?packed ?dispatch ~donors ~bounds expr =
  let ~computation, ~out_shapes, ~donors, ~pack =
    build_computation
      ?client
      ?print_hlo
      ?donate_captures
      ?packed
      ~replicas:1
      ~donors
      ~bounds
      expr
  in
  let run =
    Runtime.compile
      ?client
      ?dispatch
      ~out_shapes
      ~checked:(not (Map.is_empty bounds))
      ~donors
      computation
  in
  fun ~transfers ~result inputs consts -> run ~transfers ~result (pack inputs) consts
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
      match op with
      | Slice { value = Var v; dim = _; start = _; stop = _ }
      | Reshape { value = Var v; dims = _ }
      | Broadcast { value = Var v; dims = _ }
      | Gather { value = Var v; dim = _; indices = _ } -> record (source v)
      | Concat { values = Var v :: rest; dim = _ } ->
        let first = source v in
        if List.for_all rest ~f:(function
             | Expr.Atom.Var v -> Expr.Var.equal first (source v)
             | Value _ -> false)
        then record first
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
    Map.fold bounds ~init:Value.On_id.Set.empty ~f:(fun ~key ~data:_ keep ->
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
    ; packed_scalars : Scalar_inputs.group list
    }
  [@@deriving compare, hash, sexp_of]

  (* Host/device placements have exponentially many subsets. Once a trace has eight
     executables, share the unpacked path for any new scalar layouts. *)
  let create cache ~donors ~device_index_checks ~packed_scalars =
    let key = { donor_positions = donors; device_index_checks; packed_scalars } in
    if List.is_empty packed_scalars || Hashtbl.length cache < 8 || Hashtbl.mem cache key
    then key
    else { key with packed_scalars = [] }
  ;;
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
  ~pack_scalars
  ~check_indices
  ~dispatch
  cache
  (expr : Value.t Expr.t)
  =
  let bounds = index_bounds ~replicas:1 ~check_indices expr in
  let checks = checks_by_source expr bounds in
  let check_host_indices = check_host_indices ~direct:`Validate checks in
  let expr, after_captures =
    if Map.is_empty bounds
    then expr, bounds
    else (
      let remaining = ref bounds in
      let expr =
        Expr.mapi_consts expr ~f:(fun ~key ~data -> check_host_indices remaining key data)
      in
      expr, !remaining)
  in
  (* Every checked call reads one scalar. Share one fallback across all combinations of
     input proofs. Only fixed captures can permanently discharge a check, since retracing
     can supply different captures to the same executable. *)
  let fallback_bounds = if retrace then bounds else after_captures in
  let expr =
    if retrace then expr else embed_small_captures expr |> snapshot ?client ~transfers
  in
  let consts = Map.data expr.consts in
  let candidates = Scalar_inputs.candidates ~pack_scalars expr.parameters in
  fun ~donors inputs ->
    let inputs, device_index_checks =
      if Map.is_empty after_captures
      then inputs, false
      else (
        let remaining = ref after_captures in
        let inputs =
          List.map2_exn expr.parameters inputs ~f:(check_host_indices remaining)
        in
        inputs, not (Map.is_empty !remaining))
    in
    let packed_scalars = Scalar_inputs.select candidates inputs ~donors in
    let key = Cache_key.create cache ~donors ~device_index_checks ~packed_scalars in
    let callable =
      Hashtbl.find_or_add cache key ~default:(fun () ->
        let bounds =
          if device_index_checks then fallback_bounds else Expr.Var.Map.empty
        in
        compile
          ?client
          ?print_hlo
          ~dispatch
          ~donate_captures:retrace
          ~packed:key.packed_scalars
          ~donors
          ~bounds
          expr)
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
  ?(pack_scalars = false)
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
    specialize
      ?client
      ?print_hlo
      ~transfers
      ~result
      ~retrace
      ~pack_scalars
      ~check_indices
      ~dispatch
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
  if Map.is_empty bounds
  then fun inputs -> inputs, false
  else if not all_local
  then fun inputs -> inputs, true
  else (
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

let pmap
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~client
  ?print_hlo
  ?(pack_scalars = false)
  ?(check_indices = true)
  ?(dispatch = `Blocking)
  ?(result = `Device)
  ?(donate = fun _ -> [])
  ?(transfers = Transfers.create ())
  ~f
  ()
  : (in_ iarray -> out iarray) Staged.t
  =
  let local_devices = Openxla.Client.local_device_count client in
  let replicas = Openxla.Client.device_count client in
  let specialize in_tree_def =
    let expr, bounds =
      Fox_effect.Private.with_axis_size ~replicas ~f:(fun () ->
        build_expr (module In) (module Out) ~f ~in_tree_def)
      |> prepare_checked ~replicas ~check_indices
    in
    (* A device capture names just one buffer. Keep placement explicit and only replicate
       host captures, once per typed trace. *)
    if Map.exists expr.consts ~f:is_device
    then invalid_arg "Fox.pmap: pass device values as inputs instead of capturing them";
    let consts = replicate ~client ~transfers (Map.data expr.consts) in
    let prepare =
      replica_checks ~all_local:(local_devices = replicas) expr ~bounds ~consts
    in
    let candidates = Scalar_inputs.candidates ~pack_scalars expr.parameters in
    let cache = Hashtbl.create (module Cache_key) in
    let compile (key : Cache_key.t) =
      let checked = key.device_index_checks in
      let bounds = if checked then bounds else Expr.Var.Map.empty in
      let ~computation, ~out_shapes, ~donors, ~pack =
        build_computation
          ~client
          ?print_hlo
          ~donate_captures:false
          ~packed:key.packed_scalars
          ~replicas
          ~donors:key.donor_positions
          ~bounds
          expr
      in
      let run =
        Runtime.compile_replicated
          ~client
          ~dispatch
          ~out_shapes
          ~checked
          ~donors
          computation
      in
      let pack_inputs =
        match key.packed_scalars with
        | [] -> Fn.id
        | _ :: _ -> Iarray.map ~f:pack
      in
      fun inputs -> run ~transfers ~result ~inputs:(pack_inputs inputs) ~consts
    in
    fun ~donors inputs ->
      let inputs, device_index_checks = prepare inputs in
      let packed_scalars = Scalar_inputs.select_replicated candidates inputs ~donors in
      let key = Cache_key.create cache ~donors ~device_index_checks ~packed_scalars in
      let run = Hashtbl.find_or_add cache key ~default:(fun () -> compile key) in
      let outputs = run inputs in
      unpack_replicas (module Out) ~def:expr.out_tree_def outputs
  in
  per_replica (module In) ~name:"Fox.pmap" ~local_devices ~donate ~specialize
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

let control_parameter builder ~index shape =
  fst (parameter builder ~index ~name:("arg" ^ Int.to_string index) shape)
;;

let lower_body
  ?client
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
  let ops, _, valid =
    lower ~cuda:(is_cuda client) ~replicas expr arguments ~const_ops ~builder ~bounds
  in
  ops, valid
;;

include Control.Make (struct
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
          ~step:(fun builder ~arguments ~captures ->
            lower_body ~client ~replicas builder expr ~bounds ~arguments ~captures)
      in
      (* A valid initial carry says nothing about indices produced by later steps. Reduce
         validity across replicas once, after the last iteration. *)
      let valid = Option.map valid ~f:(all_valid main ~replicas) in
      let checked = Option.is_some valid in
      let out_shapes =
        Def.flatten def
        @ if checked then [ { Shape.dims = [::]; type_ = T Bool } ] else []
      in
      let aliases =
        List.map donors ~f:(fun parameter ->
          if parameter >= Def.length carry_def
          then invalid_arg "Fox.pmap_scan: only the carry may be donated";
          { Openxla.Computation.parameter; output = parameter })
        |> Iarray.of_list
      in
      let computation =
        Openxla.Computation.tuple_iarray
          ~aliases
          (Iarray.of_list (values @ Option.to_list valid))
      in
      if print_hlo
      then Openxla.Computation.to_hlo_text computation |> String.strip |> print_endline;
      Runtime.compile_replicated
        ~client
        ~dispatch
        ~out_shapes
        ~checked
        ~donors
        computation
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
  let check_placement = Runtime.check_placement
  let scan_pair = scan_pair
end

let scan (type a) (module State : Treeable.S with type t = a) =
  scan_pair (module Treeable.Tuple2 (State) (Value))
;;

let foo x = Value.O.(x * (x + Value.of_float 3.))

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
  (* Two host scalars can share a packed buffer. *)
  Staged.unstage
    (jit
       ~pack_scalars:true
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
    HloModule xla_call.1, entry_computation_layout={(f64[2]{0})->(f64[])}

    ENTRY xla_call.1 {
      scalars_0.1 = f64[2]{0} parameter(0)
      slice.2 = f64[1]{0} slice(scalars_0.1), slice={[0:1]}
      reshape.2 = f64[] reshape(slice.2)
      sine.1 = f64[] sine(reshape.2)
      slice.3 = f64[1]{0} slice(scalars_0.1), slice={[1:2]}
      reshape.3 = f64[] reshape(slice.3)
      cosine.1 = f64[] cosine(reshape.3)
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
