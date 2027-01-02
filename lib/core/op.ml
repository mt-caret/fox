open! Core

module Unary = struct
  type t =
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
  [@@deriving sexp, enumerate, compare, hash]

  let to_string t = [%sexp_of: t] t |> Sexp.to_string |> String.lowercase
end

module Binary = struct
  type t =
    | Add
    | Sub
    | Mul
    | Div
    | Maximum
    | Minimum
    | Eq
    | Gt
    | Lt
  [@@deriving sexp, enumerate, compare, hash]

  let to_string t = [%sexp_of: t] t |> Sexp.to_string |> String.lowercase
end

module Collective = struct
  type t =
    | Sum
    | Mean
    | All_gather of { replay_in_remat : bool }
    | Sum_scatter
    | Permute of int option iarray
    | All_to_all of
        { split_axis : int
        ; concat_axis : int
        }
  [@@deriving sexp_of, compare, hash]

  let inverse_targets ~size targets =
    let count = Iarray.length targets in
    if count <> size
    then
      Or_error.error_s
        [%message "ppermute: expected a target per rank" (size : int) (count : int)]
    else (
      let sources = Array.create ~len:size None in
      let%map.Or_error () =
        Iarray.foldi targets ~init:(Ok ()) ~f:(fun source status target ->
          let%bind.Or_error () = status in
          match target with
          | None -> Ok ()
          | Some target when target < 0 || target >= size ->
            Or_error.error_s
              [%message "ppermute: target out of range" (target : int) (size : int)]
          | Some target ->
            (match sources.(target) with
             | Some _ ->
               Or_error.error_s [%message "ppermute: duplicate target" (target : int)]
             | None ->
               sources.(target) <- Some source;
               Ok ()))
      in
      Iarray.of_array sources)
  ;;

  let transpose = function
    | (Sum | Mean) as operation -> operation
    | All_gather { replay_in_remat = _ } -> Sum_scatter
    | Sum_scatter -> All_gather { replay_in_remat = false }
    | Permute targets ->
      Permute (inverse_targets ~size:(Iarray.length targets) targets |> Or_error.ok_exn)
    | All_to_all { split_axis; concat_axis } ->
      All_to_all { split_axis = concat_axis; concat_axis = split_axis }
  ;;
end

type 'value t =
  | Unary of Unary.t * 'value
  | Binary of Binary.t * 'value * 'value
  | Cast of 'value * Type.Packed.t
  | Axis_index
  | Group_index of Mesh.Axis.t
  | Grouped of
      { operation : Collective.t
      ; axis : Mesh.Axis.t
      ; value : 'value
      }
  | Psum of 'value
  | Pmean of 'value
  | All_gather of
      { value : 'value
      ; replicas : int
      }
  | Psum_scatter of
      { value : 'value
      ; replicas : int
      }
  | Fp8_pullback of
      { value : 'value
      ; format : Operators_intf.Fp8.format
      ; scale : float
      }
  | Soft_cap of
      { input : 'value
      ; limit : float
      ; part : [ `Value | `Slope ]
      }
  | Online_log_softmax of 'value
  | Ragged_dot of
      { lhs : 'value
      ; rhs : 'value
      ; ids : 'value
      ; groups : int
      ; mode : [ `Matmul | `Matmul_transposed | `Outer_sum ]
      }
  | Custom of
      { primitive : Primitive.t
      ; operands : 'value iarray
      }
  | Quartet_linear of
      { input : 'value
      ; weight : 'value
      ; key : 'value
      ; pass : 'value Operators_intf.Quartet.pass
      }
  | Fused_qkv of
      { qkv : 'value
      ; cos : 'value
      ; sin : 'value
      ; eps : float
      ; query_scale : float
      ; pass : [ `Forward | `Tangent of 'value | `Backward of 'value ]
      }
  | Fused_attention of
      { qkv : 'value
      ; seed : 'value
      ; rate : float
      ; window : int option
      ; pass : [ `Forward | `Tangent of 'value | `Backward of 'value ]
      }
  | Fused_grouped_attention of 'value Operators_intf.Grouped_attention.t
  | Fused_layer_norm of
      { input : 'value
      ; weight : 'value
      ; eps : float
      ; kind : Operators_intf.Layer_norm.kind
      ; pass : 'value Operators_intf.Layer_norm.pass
      }
  | Random_bits of
      { key : 'value
      ; dims : int iarray
      }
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
      ; precision : Matmul_precision.t
      ; out_type : Type.Packed.t option [@sexp.option]
      }
  | Transpose of 'value
  | Permute of
      { value : 'value
      ; axes : int iarray
      }
  | Sum of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Max of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Min of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Broadcast of
      { value : 'value
      ; dims : int iarray
      }
  | Reshape of
      { value : 'value
      ; dims : int iarray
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
      }
  | Scatter_add of
      { value : 'value
      ; dim : int
      ; indices : 'value
      ; size : int
      }
[@@deriving sexp_of, compare, hash, variants]

let map t ~f =
  match t with
  | Custom { primitive; operands } ->
    Custom { primitive; operands = Iarray.map operands ~f }
  | Axis_index -> Axis_index
  | Group_index axis -> Group_index axis
  | Grouped { operation; axis; value } -> Grouped { operation; axis; value = f value }
  | Psum x -> Psum (f x)
  | Pmean x -> Pmean (f x)
  | All_gather { value; replicas } -> All_gather { value = f value; replicas }
  | Psum_scatter { value; replicas } -> Psum_scatter { value = f value; replicas }
  | Fp8_pullback { value; format; scale } ->
    Fp8_pullback { value = f value; format; scale }
  | Soft_cap { input; limit; part } -> Soft_cap { input = f input; limit; part }
  | Online_log_softmax x -> Online_log_softmax (f x)
  | Ragged_dot { lhs; rhs; ids; groups; mode } ->
    Ragged_dot { lhs = f lhs; rhs = f rhs; ids = f ids; groups; mode }
  | Unary (kind, a) -> Unary (kind, f a)
  | Binary (kind, a, b) -> Binary (kind, f a, f b)
  | Quartet_linear { input; weight; key; pass } ->
    Quartet_linear
      { input = f input
      ; weight = f weight
      ; key = f key
      ; pass = Operators_intf.Quartet.map pass ~f
      }
  | Fused_qkv { qkv; cos; sin; eps; query_scale; pass } ->
    let pass =
      match pass with
      | `Forward -> `Forward
      | `Tangent x -> `Tangent (f x)
      | `Backward x -> `Backward (f x)
    in
    Fused_qkv { qkv = f qkv; cos = f cos; sin = f sin; eps; query_scale; pass }
  | Fused_grouped_attention op -> Fused_grouped_attention (Grouped_attention.map op ~f)
  | Fused_attention { qkv; seed; rate; window; pass } ->
    let pass =
      match pass with
      | `Forward -> `Forward
      | `Tangent x -> `Tangent (f x)
      | `Backward x -> `Backward (f x)
    in
    Fused_attention { qkv = f qkv; seed = f seed; rate; window; pass }
  | Fused_layer_norm { input; weight; eps; kind; pass } ->
    Fused_layer_norm
      { input = f input
      ; weight = f weight
      ; eps
      ; kind
      ; pass = Operators_intf.Layer_norm.map pass ~f
      }
  | Random_bits { key; dims } -> Random_bits { key = f key; dims }
  | Argsort { value; dim; descending } -> Argsort { value = f value; dim; descending }
  | Cast (a, type_) -> Cast (f a, type_)
  | Argmax { value; dim; keep_dims } -> Argmax { value = f value; dim; keep_dims }
  | Take_along_axis { value; dim; indices } ->
    Take_along_axis { value = f value; dim; indices = f indices }
  | Scatter_add_along_axis { value; dim; indices; size } ->
    Scatter_add_along_axis { value = f value; dim; indices = f indices; size }
  | Select { mask; on_true; on_false } ->
    Select { mask = f mask; on_true = f on_true; on_false = f on_false }
  | Matmul { lhs; rhs; precision; out_type } ->
    Matmul { lhs = f lhs; rhs = f rhs; precision; out_type }
  | Transpose a -> Transpose (f a)
  | Permute { value; axes } -> Permute { value = f value; axes }
  | Sum { value; dims; keep_dims } -> Sum { value = f value; dims; keep_dims }
  | Max { value; dims; keep_dims } -> Max { value = f value; dims; keep_dims }
  | Min { value; dims; keep_dims } -> Min { value = f value; dims; keep_dims }
  | Broadcast { value; dims } -> Broadcast { value = f value; dims }
  | Reshape { value; dims } -> Reshape { value = f value; dims }
  | Slice { value; dim; start; stop } -> Slice { value = f value; dim; start; stop }
  | Concat { values; dim } -> Concat { values = Nonempty_list.map values ~f; dim }
  | Update_slice { base; dim; start; update } ->
    Update_slice { base = f base; dim; start = f start; update = f update }
  | Gather { value; dim; indices } -> Gather { value = f value; dim; indices = f indices }
  | Index_add { base; dim; indices; updates } ->
    Index_add { base = f base; dim; indices = f indices; updates = f updates }
  | Scatter_add { value; dim; indices; size } ->
    Scatter_add { value = f value; dim; indices = f indices; size }
;;

let as_custom = function
  | Custom { primitive; operands } -> Some (~primitive, ~operands)
  | Unary _
  | Binary _
  | Cast _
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
  | Ragged_dot _
  | Quartet_linear _
  | Fused_qkv _
  | Fused_attention _
  | Fused_grouped_attention _
  | Fused_layer_norm _
  | Random_bits _
  | Argsort _
  | Argmax _
  | Take_along_axis _
  | Scatter_add_along_axis _
  | Select _
  | Matmul _
  | Transpose _
  | Permute _
  | Sum _
  | Max _
  | Min _
  | Broadcast _
  | Reshape _
  | Slice _
  | Update_slice _
  | Concat _
  | Gather _
  | Index_add _
  | Scatter_add _ -> None
;;

let to_list = function
  | Custom { primitive = _; operands } -> Iarray.to_list operands
  | Axis_index | Group_index _ -> []
  | Grouped { operation = _; axis = _; value = a }
  | All_gather { value = a; replicas = _ }
  | Psum_scatter { value = a; replicas = _ }
  | Psum a
  | Pmean a -> [ a ]
  | Ragged_dot { lhs; rhs; ids; groups = _; mode = _ } -> [ lhs; rhs; ids ]
  | Quartet_linear { input; weight; key; pass } ->
    let rest =
      match pass with
      | Forward -> []
      | Tangent { input; weight } -> [ input; weight ]
      | Backward { cotangent; wrt = _ } -> [ cotangent ]
    in
    input :: weight :: key :: rest
  | Fused_qkv { qkv; cos; sin; eps = _; query_scale = _; pass } ->
    (match pass with
     | `Forward -> [ qkv; cos; sin ]
     | `Tangent x | `Backward x -> [ qkv; cos; sin; x ])
  | Fused_attention { qkv; seed; rate = _; window = _; pass } ->
    (match pass with
     | `Forward -> [ qkv; seed ]
     | `Tangent x | `Backward x -> [ qkv; seed; x ])
  | Fused_grouped_attention op -> Grouped_attention.operands op
  | Fused_layer_norm { input; weight; eps = _; kind = _; pass } ->
    let rest =
      match pass with
      | Forward -> []
      | Tangent { input; weight } -> [ input; weight ]
      | Backward { cotangent; skip; wrt = _ } -> cotangent :: Option.to_list skip
    in
    input :: weight :: rest
  | Argsort { value = a; dim = _; descending = _ }
  | Random_bits { key = a; dims = _ }
  | Fp8_pullback { value = a; format = _; scale = _ }
  | Soft_cap { input = a; limit = _; part = _ }
  | Online_log_softmax a
  | Cast (a, _)
  | Argmax { value = a; dim = _; keep_dims = _ }
  | Unary (_, a) -> [ a ]
  | Take_along_axis { value; dim = _; indices }
  | Scatter_add_along_axis { value; dim = _; indices; size = _ } -> [ value; indices ]
  | Binary (_, a, b) -> [ a; b ]
  | Select { mask; on_true; on_false } -> [ mask; on_true; on_false ]
  | Matmul { lhs; rhs; precision = _; out_type = _ } -> [ lhs; rhs ]
  | Transpose a -> [ a ]
  | Permute { value; axes = _ } -> [ value ]
  | Sum { value; dims = _; keep_dims = _ }
  | Max { value; dims = _; keep_dims = _ }
  | Min { value; dims = _; keep_dims = _ } -> [ value ]
  | Broadcast { value; dims = _ } -> [ value ]
  | Reshape { value; dims = _ } -> [ value ]
  | Slice { value; dim = _; start = _; stop = _ } -> [ value ]
  | Index_add { base; dim = _; indices; updates } -> [ base; indices; updates ]
  | Update_slice { base; dim = _; start; update } -> [ base; start; update ]
  | Gather { value; dim = _; indices } | Scatter_add { value; dim = _; indices; size = _ }
    -> [ value; indices ]
  | Concat { values; dim = _ } -> Nonempty_list.to_list values
;;

(* Communication, checkpointing and replay barriers must agree. Classify each operation
   once so adding an operation requires choosing its replay behavior. *)
let replay_kind = function
  | Custom { primitive; operands = _ } ->
    (match Primitive.cost primitive with
     | `Cheap -> `Ordinary
     | `Product -> `Product
     | `Shared_product -> `Shared_product)
  | Grouped { operation; axis = _; value = _ } ->
    (match operation with
     | All_gather { replay_in_remat = true } -> `Replayed_gather
     | All_gather { replay_in_remat = false }
     | Sum | Mean | Sum_scatter | Permute _ | All_to_all _ -> `Collective)
  | Psum _ | Pmean _ | All_gather _ | Psum_scatter _ -> `Collective
  | Matmul _ | Ragged_dot _ | Quartet_linear _ -> `Product
  | Fused_attention _ | Fused_grouped_attention _ -> `Shared_product
  | Unary _
  | Binary _
  | Cast _
  | Axis_index
  | Group_index _
  | Fp8_pullback _
  | Soft_cap _
  | Online_log_softmax _
  | Fused_qkv _
  | Fused_layer_norm _
  | Random_bits _
  | Argsort _
  | Argmax _
  | Take_along_axis _
  | Scatter_add_along_axis _
  | Select _
  | Transpose _
  | Permute _
  | Sum _
  | Max _
  | Min _
  | Broadcast _
  | Reshape _
  | Slice _
  | Update_slice _
  | Concat _
  | Gather _
  | Index_add _
  | Scatter_add _ -> `Ordinary
;;

let is_collective op =
  match replay_kind op with
  | `Collective | `Replayed_gather -> true
  | `Ordinary | `Product | `Shared_product -> false
;;

let is_replayed_gather op =
  match replay_kind op with
  | `Replayed_gather -> true
  | `Collective | `Ordinary | `Product | `Shared_product -> false
;;

let checkpoint op ~policy =
  match replay_kind op with
  | `Collective -> `Save
  | `Replayed_gather | `Ordinary -> `Recompute
  | `Product ->
    (match policy with
     | `Recompute -> `Recompute
     | `Save_products -> `Save)
  | `Shared_product ->
    (match policy with
     | `Recompute -> `Recompute
     | `Save_products -> `Share_forward)
;;

let eval (type a) (module M : Operators_intf.S with type t = a) (t : a t) =
  let check_axis_size replicas =
    let actual = M.Parallel.axis_size () in
    if replicas <> actual
    then
      raise_s
        [%message "Unexpected replica count" ~expected:(replicas : int) (actual : int)]
  in
  match t with
  | Custom { primitive; operands } -> M.For_backend.custom ~primitive ~operands
  | Axis_index -> M.Parallel.axis_index ()
  | Group_index axis -> M.Parallel.Group.axis_index ~axis ()
  | Grouped { operation; axis; value } ->
    let module G = M.Parallel.Group in
    (match operation with
     | Sum -> G.psum ~axis value
     | Mean -> G.pmean ~axis value
     | All_gather { replay_in_remat } -> G.all_gather ~axis ~replay_in_remat value
     | Sum_scatter -> G.psum_scatter ~axis value
     | Permute targets -> G.ppermute ~axis ~targets value
     | All_to_all { split_axis; concat_axis } ->
       G.all_to_all ~axis ~split_axis ~concat_axis value)
  | Psum x -> M.Parallel.psum x
  | Pmean x -> M.Parallel.pmean x
  | All_gather { value; replicas } ->
    check_axis_size replicas;
    M.Parallel.all_gather value
  | Psum_scatter { value; replicas } ->
    check_axis_size replicas;
    M.Parallel.psum_scatter value
  | Unary (kind, a) ->
    let f =
      match kind with
      | Neg -> M.neg
      | Sin -> M.sin
      | Cos -> M.cos
      | Sqrt -> M.sqrt
      | Exp -> M.exp
      | Log -> M.log
      | Sigmoid -> M.sigmoid
      | Tanh -> M.tanh
      | Erf -> M.erf
      | Round_e4m3fn -> M.round_e4m3fn
      | Round_e5m2 -> M.round_e5m2
    in
    f a
  | Binary (kind, a, b) ->
    let f =
      match kind with
      | Add -> M.add
      | Sub -> M.sub
      | Mul -> M.mul
      | Div -> M.div
      | Maximum -> M.maximum
      | Minimum -> M.minimum
      | Eq -> M.eq
      | Gt -> M.gt
      | Lt -> M.lt
    in
    f a b
  | Fused_grouped_attention op -> M.For_backend.fused_grouped_attention op
  | Fused_qkv { qkv; cos; sin; eps; query_scale; pass } ->
    M.For_backend.fused_qkv qkv ~cos ~sin ~eps ~query_scale ~pass
  | Fused_attention { qkv; seed; rate; window; pass } ->
    M.For_backend.fused_attention qkv ~seed ~rate ~window ~pass
  | Quartet_linear { input; weight; key; pass } ->
    M.For_backend.quartet_linear ~key ~weight ~pass input
  | Fused_layer_norm { input; weight; eps; kind; pass } ->
    M.For_backend.fused_layer_norm input ~kind ~weight ~eps ~pass
  | Fp8_pullback { value; format; scale } ->
    M.For_backend.fp8_pullback value ~format ~scale
  | Soft_cap { input; limit; part } -> M.For_backend.soft_cap input ~limit ~part
  | Online_log_softmax x -> M.For_backend.online_log_softmax x
  | Ragged_dot { lhs; rhs; ids; groups; mode } ->
    M.For_backend.ragged_dot ~lhs ~rhs ~ids ~groups ~mode
  | Random_bits { key; dims } -> M.random_bits ~dims key
  | Argsort { value; dim; descending } -> M.argsort value ~dim ~descending
  | Cast (value, T type_) -> M.cast value type_
  | Argmax { value; dim; keep_dims } -> M.argmax value ~dim ~keep_dims
  | Take_along_axis { value; dim; indices } -> M.take_along_axis value ~dim ~indices
  | Scatter_add_along_axis { value; dim; indices; size } ->
    M.scatter_add_along_axis value ~dim ~indices ~size
  | Select { mask; on_true; on_false } -> M.select ~mask ~on_true ~on_false
  | Matmul { lhs; rhs; precision; out_type } -> M.matmul ~precision ?out_type lhs rhs
  | Transpose a -> M.transpose a
  | Permute { value; axes } -> M.permute value ~axes
  | Sum { value; dims; keep_dims } -> M.sum value ~dims ~keep_dims
  | Max { value; dims; keep_dims } -> M.max value ~dims ~keep_dims
  | Min { value; dims; keep_dims } -> M.min value ~dims ~keep_dims
  | Broadcast { value; dims } -> M.broadcast value ~dims
  | Reshape { value; dims } -> M.reshape value ~dims
  | Slice { value; dim; start; stop } -> M.slice value ~dim ~start ~stop
  | Update_slice { base; dim; start; update } -> M.update_slice base ~dim ~start ~update
  | Concat { values; dim } -> M.concat values ~dim
  | Gather { value; dim; indices } -> M.gather value ~dim ~indices
  | Index_add { base; dim; indices; updates } -> M.index_add base ~dim ~indices ~updates
  | Scatter_add { value; dim; indices; size } -> M.scatter_add value ~dim ~indices ~size
;;

let to_string t ~f =
  let ints values =
    Iarray.to_list values |> List.map ~f:Int.to_string |> String.concat ~sep:", "
  in
  match t with
  | Custom { primitive; operands } ->
    let names = Iarray.to_list operands |> List.map ~f |> String.concat ~sep:", " in
    let description = Primitive.sexp_of_t primitive |> Sexp.to_string_hum in
    [%string "%{description}(%{names})"]
  | Ragged_dot { lhs; rhs; ids; groups; mode } ->
    let pass =
      match mode with
      | `Matmul -> "matmul"
      | `Matmul_transposed -> "matmul_transposed"
      | `Outer_sum -> "outer_sum"
    in
    [%string "ragged_%{pass} %{f lhs} %{f rhs} ids=%{f ids} groups=%{groups#Int}"]
  | Fused_qkv { qkv; cos; sin; eps; query_scale; pass } ->
    let pass =
      match pass with
      | `Forward -> ""
      | `Tangent x -> [%string " tangent=%{f x}"]
      | `Backward x -> [%string " cotangent=%{f x}"]
    in
    [%string
      "fused_qkv %{f qkv} cos=%{f cos} sin=%{f sin} eps=%{eps#Float} \
       query_scale=%{query_scale#Float}%{pass}"]
  | Fused_grouped_attention op ->
    let op = Grouped_attention.map op ~f in
    "fused_grouped_attention "
    ^ Sexp.to_string_hum ([%sexp_of: string Grouped_attention.t] op)
  | Fused_attention { qkv; seed; rate; window; pass } ->
    let pass =
      match pass with
      | `Forward -> ""
      | `Tangent x -> [%string " tangent=%{f x}"]
      | `Backward x -> [%string " cotangent=%{f x}"]
    in
    let limit =
      match window with
      | None -> ""
      | Some n -> [%string " window=%{n#Int}"]
    in
    [%string "fused_attention %{f qkv} seed=%{f seed} rate=%{rate#Float}%{limit}%{pass}"]
  | Quartet_linear { input; weight; key; pass } ->
    let detail =
      match pass with
      | Forward -> ""
      | Tangent { input; weight } -> [%string " d_input=%{f input} d_weight=%{f weight}"]
      | Backward { cotangent; wrt = `Input } -> [%string " d_input_from=%{f cotangent}"]
      | Backward { cotangent; wrt = `Weight } -> [%string " d_weight_from=%{f cotangent}"]
    in
    [%string "quartet_linear %{f input} weight=%{f weight} key=%{f key}%{detail}"]
  | Fused_layer_norm { input; weight; eps; kind; pass } ->
    let pass =
      match pass with
      | Forward -> ""
      | Tangent { input; weight } -> [%string " d_input=%{f input} d_weight=%{f weight}"]
      | Backward { cotangent; skip; wrt } ->
        let wrt =
          match wrt with
          | `Input -> "input"
          | `Weight -> "weight"
        in
        let skip =
          Option.value_map skip ~default:"" ~f:(fun x -> [%string " skip=%{f x}"])
        in
        [%string " cotangent=%{f cotangent}%{skip} wrt=%{wrt}"]
    in
    [%string
      "fused_%{Operators_intf.Layer_norm.name kind} %{f input} weight=%{f weight} \
       eps=%{eps#Float}%{pass}"]
  | Axis_index -> "axis_index"
  | Group_index axis -> [%string "axis_index %{Mesh.Axis.name axis}"]
  | Grouped { operation; axis; value } ->
    let operation = Sexp.to_string_hum [%sexp (operation : Collective.t)] in
    [%string "%{operation} %{f value} axis=%{Mesh.Axis.name axis}"]
  | Psum x -> [%string "psum %{f x}"]
  | Pmean x -> [%string "pmean %{f x}"]
  | All_gather { value; replicas } ->
    [%string "all_gather %{f value} replicas=%{replicas#Int}"]
  | Psum_scatter { value; replicas } ->
    [%string "psum_scatter %{f value} replicas=%{replicas#Int}"]
  | Fp8_pullback { value; format; scale } ->
    let format = Operators_intf.Fp8.sexp_of_format format |> Sexp.to_string in
    sprintf "fp8_pullback %s %g %s" format scale (f value)
  | Soft_cap { input; limit; part } ->
    sprintf
      "soft_cap%s %g %s"
      (match part with
       | `Value -> ""
       | `Slope -> "_slope")
      limit
      (f input)
  | Online_log_softmax x -> [%string "online_log_softmax %{f x}"]
  | Random_bits { key; dims } -> [%string "random_bits %{f key} dims=[%{ints dims}]"]
  | Argsort { value; dim; descending } ->
    [%string "argsort %{f value} dim=%{dim#Int} descending=%{descending#Bool}"]
  | Cast (value, type_) ->
    let type_ = [%sexp_of: Type.Packed.t] type_ |> Sexp.to_string in
    [%string "cast %{f value} %{type_}"]
  | Argmax { value; dim; keep_dims } ->
    [%string "argmax %{f value} dim=%{dim#Int} keep_dims=%{keep_dims#Bool}"]
  | Take_along_axis { value; dim; indices } ->
    [%string "take_along_axis %{f value} dim=%{dim#Int} indices=%{f indices}"]
  | Scatter_add_along_axis { value; dim; indices; size } ->
    [%string
      "scatter_add_along_axis %{f value} dim=%{dim#Int} indices=%{f indices} \
       size=%{size#Int}"]
  | Unary (kind, a) -> [%string "%{kind#Unary} %{f a}"]
  | Binary (kind, a, b) -> [%string "%{kind#Binary} %{f a} %{f b}"]
  | Select { mask; on_true; on_false } ->
    [%string "select %{f mask} %{f on_true} %{f on_false}"]
  | Matmul { lhs; rhs; precision; out_type } ->
    let output =
      match out_type with
      | None -> ""
      | Some t -> " out_type=" ^ Sexp.to_string ([%sexp_of: Type.Packed.t] t)
    in
    let suffix =
      match precision with
      | `Default -> ""
      | `High -> " precision=high"
      | `Highest -> " precision=highest"
    in
    [%string "matmul %{f lhs} %{f rhs}%{suffix}%{output}"]
  | Transpose a -> [%string "transpose %{f a}"]
  | Permute { value; axes } -> [%string "permute %{f value} axes=[%{ints axes}]"]
  | Sum { value; dims; keep_dims }
  | Max { value; dims; keep_dims }
  | Min { value; dims; keep_dims } ->
    let name = String.lowercase (Variants.to_name t) in
    let dims =
      match dims with
      | `All -> "all"
      | `Just dims ->
        let dims =
          Nonempty_list.to_list dims
          |> List.map ~f:Int.to_string
          |> String.concat ~sep:", "
        in
        [%string "[%{dims}]"]
    in
    [%string "%{name} %{f value} dims=%{dims} keep_dims=%{keep_dims#Bool}"]
  | Broadcast { value; dims } -> [%string "broadcast %{f value} dims=[%{ints dims}]"]
  | Reshape { value; dims } -> [%string "reshape %{f value} dims=[%{ints dims}]"]
  | Slice { value; dim; start; stop } ->
    [%string "slice %{f value} dim=%{dim#Int} start=%{start#Int} stop=%{stop#Int}"]
  | Concat { values; dim } ->
    let values = Nonempty_list.to_list values |> List.map ~f |> String.concat ~sep:" " in
    [%string "concat %{values} dim=%{dim#Int}"]
  | Update_slice { base; dim; start; update } ->
    [%string "update_slice %{f base} dim=%{dim#Int} start=%{f start} update=%{f update}"]
  | Gather { value; dim; indices } ->
    [%string "gather %{f value} dim=%{dim#Int} indices=%{f indices}"]
  | Index_add { base; dim; indices; updates } ->
    [%string
      "index_add %{f base} dim=%{dim#Int} indices=%{f indices} updates=%{f updates}"]
  | Scatter_add { value; dim; indices; size } ->
    [%string
      "scatter_add %{f value} dim=%{dim#Int} indices=%{f indices} size=%{size#Int}"]
;;

let axis_of_rank ~rank dim =
  if dim < -rank || dim >= rank then None else Some (if dim < 0 then dim + rank else dim)
;;

let normalize_dim dims dim =
  match axis_of_rank ~rank:(Iarray.length dims) dim with
  | Some axis -> Ok axis
  | None ->
    Or_error.error_s [%message "dimension out of bounds" (dim : int) (dims : int iarray)]
;;

(* The entire update must fit. All starting positions from zero through the last fitting
   offset are valid, so the exclusive upper bound is one greater. *)
let update_bound ~base ~dim ~update =
  let%bind.Or_error dim = normalize_dim base dim in
  if Iarray.length update <> Iarray.length base
     || update.:(dim) <= 0
     || update.:(dim) > base.:(dim)
     || not (Iarray.for_alli update ~f:(fun i n -> i = dim || n = base.:(i)))
  then
    Or_error.error_s
      [%message
        "Invalid update slice" (base : int iarray) (dim : int) (update : int iarray)]
  else Ok (base.:(dim) - update.:(dim) + 1)
;;

let index_bound t ~dims =
  match t with
  | Update_slice { base; dim; start; update } ->
    Some (start, update_bound ~base:(dims base) ~dim ~update:(dims update) |> ok_exn)
  | Ragged_dot { ids; groups; lhs = _; rhs = _; mode = _ } -> Some (ids, groups)
  | Index_add { base = value; dim; indices; updates = _ }
  | Take_along_axis { value; dim; indices }
  | Gather { value; dim; indices } ->
    let shape = dims value in
    let dim = normalize_dim shape dim |> ok_exn in
    Some (indices, shape.:(dim))
  | Scatter_add_along_axis { value = _; dim = _; indices; size }
  | Scatter_add { value = _; dim = _; indices; size } -> Some (indices, size)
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
  | Custom _
  | Quartet_linear _
  | Random_bits _
  | Argsort _
  | Cast _
  | Argmax _
  | Unary _
  | Binary _
  | Select _
  | Matmul _
  | Transpose _
  | Permute _
  | Sum _
  | Max _
  | Min _
  | Broadcast _
  | Reshape _
  | Slice _
  | Concat _ -> None
;;

let normalize_scatter_dim ~updates ~indices dim =
  let rank = Iarray.length updates - Iarray.length indices + 1 in
  match axis_of_rank ~rank dim with
  | Some axis -> Ok axis
  | None ->
    Or_error.error_s
      [%message
        "scatter dimension out of bounds"
          (dim : int)
          (updates : int iarray)
          (indices : int iarray)]
;;

let replace_dims dims ~dim ~length ~with_ =
  let rank = Iarray.length dims in
  if dim < 0 || length < 0 || length > rank - dim
  then invalid_arg "replace_dims: span out of bounds";
  let inserted = Iarray.length with_ in
  Iarray.init
    (rank - length + inserted)
    ~f:(fun i ->
      if i < dim
      then dims.:(i)
      else if i < dim + inserted
      then with_.:(i - dim)
      else dims.:(i - inserted + length))
;;

let check_indices ~indices ~size =
  match Shape.type_ indices with
  | T Float | T Float32 | T Bfloat16 | T Bool ->
    Or_error.error_s [%message "expected Int64 indices" (indices : Shape.t)]
  | T Int64 ->
    if size = 0 && not (Iarray.mem (Shape.dims indices) 0 ~equal:Int.equal)
    then Or_error.error_s [%message "cannot index an empty axis" (indices : Shape.t)]
    else Ok ()
;;

let transpose_axes ~rank =
  if rank < 2 then invalid_arg "transpose requires at least two axes";
  Iarray.init rank ~f:(fun i ->
    if i = rank - 2 then rank - 1 else if i = rank - 1 then rank - 2 else i)
;;

let inverse_permutation_exn axes =
  Iarray.create ~len:(Iarray.length axes) (-1) ~mutate:(fun inverse ->
    for i = 0 to Iarray.length axes - 1 do
      let axis = axes.:(i) in
      if inverse.(axis) <> -1 then invalid_arg "duplicate axis in permutation";
      inverse.(axis) <- i
    done)
;;

let rec infer_shape (t : Shape.t t) : Shape.t Or_error.t =
  let require_float = function
    | Type.Packed.T Type.Float | T Float32 | T Bfloat16 -> Ok ()
    | (T Bool | T Int64) as type_ ->
      let name = Variants.to_name t in
      let dtype = [%sexp_of: Type.Packed.t] type_ |> Sexp.to_string in
      Or_error.error_s
        [%message
          [%string "infer_shape: %{name}: %{dtype} not supported"] ~op:(t : Shape.t t)]
  in
  let require_numeric = function
    | Type.Packed.T Type.Int64 -> Ok ()
    | (T Bool | T Float | T Float32 | T Bfloat16) as other -> require_float other
  in
  match t with
  | Custom { primitive; operands } -> Primitive.infer primitive operands
  | Axis_index | Group_index _ -> Ok { Shape.dims = [::]; type_ = T Int64 }
  | Grouped { operation; axis; value } ->
    let size = Mesh.Axis.size axis in
    (match operation with
     | Sum -> infer_shape (Psum value)
     | Mean -> infer_shape (Pmean value)
     | All_gather { replay_in_remat = _ } ->
       infer_shape (All_gather { value; replicas = size })
     | Sum_scatter -> infer_shape (Psum_scatter { value; replicas = size })
     | Permute targets ->
       let%map.Or_error (_ : int option iarray) =
         Collective.inverse_targets ~size targets
       in
       value
     | All_to_all { split_axis; concat_axis } ->
       let%bind.Or_error split_axis = normalize_dim value.dims split_axis in
       let%bind.Or_error concat_axis = normalize_dim value.dims concat_axis in
       let width = value.dims.:(split_axis) in
       if width % size <> 0
       then
         Or_error.error_s
           [%message
             "all_to_all: uneven split" (split_axis : int) (width : int) (size : int)]
       else if split_axis = concat_axis
       then Ok value
       else if value.dims.:(concat_axis) > Int.max_value / size
       then Or_error.error_string "all_to_all: output dimension overflows"
       else (
         let dims = Iarray.set value.dims split_axis (width / size) in
         let dims = Iarray.set dims concat_axis (dims.:(concat_axis) * size) in
         Ok { value with dims }))
  | Psum x -> Or_error.map (require_numeric x.type_) ~f:(fun () -> x)
  | Pmean x -> Or_error.map (require_float x.type_) ~f:(fun () -> x)
  | (All_gather { replicas; _ } | Psum_scatter { replicas; _ }) when replicas < 1 ->
    Or_error.error_s [%message "Expected at least one replica" (replicas : int)]
  | All_gather { value; replicas } ->
    Ok { value with dims = Iarray.append [: replicas :] value.dims }
  | Psum_scatter { value; replicas } ->
    if Iarray.is_empty value.dims || value.dims.:(0) <> replicas
    then
      Or_error.error_s
        [%message
          "psum_scatter: expected one leading row per replica"
            (replicas : int)
            ~dims:(value.dims : int iarray)]
    else
      Or_error.map (require_numeric value.type_) ~f:(fun () ->
        { value with dims = Iarray.subo value.dims ~pos:1 })
  | Fp8_pullback { value; format = _; scale } ->
    if Type.Packed.equal value.type_ (T Bfloat16) && Operators_intf.Fp8.valid_scale scale
    then Ok value
    else
      Or_error.error_string "fp8_pullback: expected a Bfloat16 tangent and a valid scale"
  | Soft_cap { input; limit; part } ->
    if (not (Type.Packed.equal input.type_ (T Bfloat16)))
       || not (Float.between limit ~low:0x1p-126 ~high:0x1.fep127)
    then
      Or_error.error_string
        "Fox.soft_cap: expected Bfloat16 logits and a limit in the positive normal \
         Bfloat16 range"
    else
      Ok
        { input with
          type_ =
            (match part with
             | `Value -> T Bfloat16
             | `Slope -> T Float32)
        }
  | Online_log_softmax input ->
    (* The CUDA grid has one program per row. Its base pointer uses a 64-bit offset. The
       signed 32-bit column loop increments by 4096 on the final iteration, even for a
       partial tile. Check the Float32 byte size too. *)
    let elements =
      Iarray.fold input.dims ~init:1 ~f:(fun n dim ->
        if dim <= 0 || n > Int.max_value / 4 / dim then 0 else n * dim)
    in
    let width = if Iarray.is_empty input.dims then 0 else Iarray.last_exn input.dims in
    (match input.type_ with
     | T Bfloat16
       when elements > 0
            && width > 0
            && width <= 0x7fff_f000
            && elements / width <= 0x7fff_ffff -> Ok { input with type_ = T Float32 }
     | _ ->
       Or_error.error_s
         [%message
           "online_log_softmax: expected a nonempty Bfloat16 tensor with 32-bit row and \
            column counts"
             ~op:(t : Shape.t t)])
  | Quartet_linear { input; weight; key; pass } ->
    let invalid message =
      Or_error.error_s
        [%message [%string "quartet_linear: %{message}"] ~op:(t : Shape.t t)]
    in
    let valid n = n > 0 && n % 128 = 0 in
    (match input.type_, input.dims, weight.type_, weight.dims, key.type_, key.dims with
     | T Bfloat16, [: m; k :], T Bfloat16, [: n; width :], T Int64, [::]
       when valid m && valid n && valid k && width = k ->
       let result = { input with dims = [: m; n :] } in
       (match pass with
        | Forward -> Ok result
        | Tangent { input = dx; weight = dw }
          when Shape.equal dx input && Shape.equal dw weight -> Ok result
        | Backward { cotangent; wrt } when Shape.equal cotangent result ->
          Ok
            (match wrt with
             | `Input -> input
             | `Weight -> weight)
        | Tangent _ | Backward _ -> invalid "direction shape or type mismatch")
     | _ ->
       invalid
         "expected BF16 [m,k] and [n,k] with positive multiples of 128 and a scalar \
          Int64 key")
  | Fused_qkv { qkv; cos; sin; eps; query_scale; pass } ->
    let invalid message =
      Or_error.error_s [%message [%string "fused_qkv: %{message}"] ~op:(t : Shape.t t)]
    in
    (* The kernel uses signed 32-bit offsets. No masked lanes or padding. *)
    let elements =
      Iarray.fold qkv.dims ~init:1 ~f:(fun n dim ->
        if dim <= 0 || n > 0x7fff_ffff / dim then 0 else n * dim)
    in
    let f32 x = Float32.to_float (Float32.of_float x) in
    (match qkv.type_, qkv.dims with
     | T Bfloat16, [: _; time; 3; _; depth :]
       when elements > 0 && depth >= 8 && depth <= 256 && Int.is_pow2 depth ->
       let table = { Shape.dims = [: time; depth / 2 :]; type_ = T Float32 } in
       if not (Shape.equal cos table && Shape.equal sin table)
       then invalid "expected Float32 sine and cosine tables of shape [time, depth / 2]"
       else if not (Float.is_finite (f32 eps) && Float.(f32 eps > 0.))
       then invalid "eps must be finite and positive in Float32"
       else if not (Float.is_finite (f32 query_scale))
       then invalid "query_scale must be finite in Float32"
       else (
         match pass with
         | `Forward -> Ok qkv
         | (`Tangent dx | `Backward dx) when Shape.equal dx qkv -> Ok qkv
         | `Tangent _ | `Backward _ -> invalid "direction shape or type mismatch")
     | _ ->
       invalid
         "expected nonempty BF16 [batch, time, 3, heads, depth] with at most 2^31 - 1 \
          elements and power-of-two depth from 8 through 256")
  | Fused_attention { qkv; seed; rate; window; pass } ->
    let invalid message =
      Or_error.error_s
        [%message [%string "fused_attention: %{message}"] ~op:(t : Shape.t t)]
    in
    (match qkv.type_, qkv.dims, seed.type_, seed.dims with
     | T Bfloat16, [: batch; time; 3; heads; depth :], T Int64, [::]
       when batch > 0 && time > 0 && heads > 0 && depth > 0 && depth % 8 = 0 ->
       let output =
         { Shape.dims = [: batch; time; heads; depth :]; type_ = T Bfloat16 }
       in
       if Option.exists window ~f:(fun w -> w <= 0)
       then invalid "expected a positive number of visible keys"
       else if not Float.(rate >= 0. && rate < 1.)
       then invalid "expected a dropout rate in [0, 1)"
       else (
         match pass with
         | `Forward -> Ok output
         | `Tangent dx when Shape.equal dx qkv -> Ok output
         | `Backward dy when Shape.equal dy output -> Ok qkv
         | `Tangent _ | `Backward _ -> invalid "direction shape or type mismatch")
     | _ ->
       invalid
         "expected nonempty BF16 [batch, time, 3, heads, depth] with depth a multiple of \
          8 and a scalar Int64 key")
  | Fused_grouped_attention op -> Grouped_attention.infer_shape op
  | Fused_layer_norm { input; weight; eps; kind; pass } ->
    let invalid reason =
      Or_error.error_s
        [%message
          [%string "fused_%{Operators_intf.Layer_norm.name kind}: %{reason}"]
            ~op:(t : Shape.t t)]
    in
    (* TTIR uses signed 32-bit offsets, including masked lanes in the last tile. *)
    let elements =
      Iarray.fold input.dims ~init:1 ~f:(fun n dim ->
        if dim <= 0 || n > (0x7fff_ffff - 1024) / dim then 0 else n * dim)
    in
    let eps = Float32.to_float (Float32.of_float eps) in
    (match input.type_, weight.type_, weight.dims with
     | (T Float32 | T Bfloat16), T Float32, [: width :]
       when (not (Iarray.is_empty input.dims))
            && Iarray.last_exn input.dims = width
            && width >= 8
            && width <= 1024
            && width % 8 = 0
            && elements > 0 ->
       let output = { input with type_ = T Bfloat16 } in
       if not (Float.is_finite eps && Float.(eps > 0.))
       then invalid "eps must be finite and positive in Float32"
       else (
         match pass with
         | Forward -> Ok output
         | Tangent { input = dx; weight = dw }
           when Shape.equal dx input && Shape.equal dw weight -> Ok output
         | Backward { cotangent; skip; wrt }
           when Shape.equal cotangent output && Option.for_all skip ~f:(Shape.equal input)
           ->
           Ok
             (match wrt with
              | `Input -> input
              | `Weight -> weight)
         | Tangent _ | Backward _ -> invalid "direction shape or type mismatch")
     | _ ->
       invalid
         "expected a nonempty Float32 or Bfloat16 input with 32-bit offsets and a \
          Float32 gain matching its final axis (a multiple of 8 up to 1024)")
  | Random_bits { key; dims } ->
    if not (Type.Packed.equal key.type_ (T Int64) && Iarray.is_empty key.dims)
    then Or_error.error_string "random_bits: expected a scalar Int64 key"
    else if Iarray.exists dims ~f:(fun d -> d < 0)
    then Or_error.error_string "random_bits: expected nonnegative dimensions"
    else Ok { Shape.dims; type_ = T Int64 }
  | Ragged_dot { lhs; rhs; ids; groups; mode } ->
    let invalid () =
      Or_error.error_s
        [%message
          "ragged_dot: expected nonempty, compatible Float32 or Bfloat16 matrices and an \
           Int64 group ID per row"
            ~op:(t : Shape.t t)]
    in
    let valid n = n > 0 && n <= 0x7fff_ffff in
    let result dims = Ok { lhs with dims } in
    let supported =
      match lhs.type_ with
      | T (Float32 | Bfloat16) -> Type.Packed.equal lhs.type_ rhs.type_
      | T (Bool | Int64 | Float) -> false
    in
    (match ids.dims with
     | [: rows :]
       when supported
            && Type.Packed.equal ids.type_ (T Int64)
            && valid groups
            && Iarray.for_all lhs.dims ~f:valid
            && Iarray.for_all rhs.dims ~f:valid ->
       (match mode, lhs.dims, rhs.dims with
        | `Matmul, [: n; d :], [: e; k; h :] when n = rows && d = k && groups = e ->
          result [: n; h :]
        | `Matmul_transposed, [: n; h :], [: e; d; k :]
          when n = rows && h = k && groups = e -> result [: n; d :]
        | `Outer_sum, [: n; d :], [: m; h :] when n = rows && m = rows ->
          result [: groups; d; h :]
        | (`Matmul | `Matmul_transposed | `Outer_sum), _, _ -> invalid ())
     | _ -> invalid ())
  | Argsort { value = { dims; type_ }; dim; descending = _ } ->
    let%bind.Or_error () = require_numeric type_ in
    let%map.Or_error (_ : int) = normalize_dim dims dim in
    { Shape.dims; type_ = T Int64 }
  | Cast ({ dims; type_ = _ }, type_) -> Ok { dims; type_ }
  | Argmax { value = { dims; type_ }; dim; keep_dims } ->
    let%bind.Or_error () = require_numeric type_ in
    let%bind.Or_error dim = normalize_dim dims dim in
    if dims.:(dim) = 0
    then Or_error.error_s [%message "infer_shape: Argmax: empty axis" ~op:(t : Shape.t t)]
    else (
      let with_ = if keep_dims then [: 1 :] else [::] in
      Ok { Shape.dims = replace_dims dims ~dim ~length:1 ~with_; type_ = T Int64 })
  | Take_along_axis { value = { dims; type_ }; dim; indices } ->
    let%bind.Or_error dim = normalize_dim dims dim in
    let%bind.Or_error () = check_indices ~indices ~size:dims.:(dim) in
    if Iarray.length indices.dims <> Iarray.length dims
       || not (Iarray.for_alli indices.dims ~f:(fun i n -> i = dim || n = dims.:(i)))
    then
      Or_error.error_s
        [%message
          "infer_shape: Take_along_axis: incompatible index shape" ~op:(t : Shape.t t)]
    else Ok { Shape.dims = indices.dims; type_ }
  | Scatter_add_along_axis { value = { dims; type_ }; dim; indices; size } ->
    let%bind.Or_error () = require_float type_ in
    let%bind.Or_error dim = normalize_dim dims dim in
    let%bind.Or_error () = check_indices ~indices ~size in
    if size < 0 || not ([%equal: int iarray] dims indices.dims)
    then
      Or_error.error_s
        [%message
          "infer_shape: Scatter_add_along_axis: invalid updates or size"
            ~op:(t : Shape.t t)]
    else Ok { Shape.dims = Iarray.set dims dim size; type_ }
  | Unary (((Round_e4m3fn | Round_e5m2) as kind), shape) ->
    if Type.Packed.equal shape.type_ (T Float32)
    then Ok shape
    else (
      let message = Unary.to_string kind ^ " requires Float32" in
      Or_error.error_s [%message message ~type_:(shape.type_ : Type.Packed.t)])
  | Unary (Neg, shape) -> Or_error.map (require_numeric shape.type_) ~f:(fun () -> shape)
  | Unary ((Sin | Cos | Sqrt | Exp | Log | Sigmoid | Tanh | Erf), shape) ->
    Or_error.map (require_float shape.type_) ~f:(fun () -> shape)
  | Binary (binary_op, { dims = dims1; type_ = type1 }, { dims = dims2; type_ = type2 })
    ->
    let%map.Or_error () =
      if [%equal: int iarray] dims1 dims2
      then Ok ()
      else Or_error.error_s [%message "infer_dims: dims mismatch" ~op:(t : Shape.t t)]
    and () =
      let supported =
        match binary_op with
        | Eq -> true
        | Div -> Type.Packed.is_float type1
        | Add | Sub | Mul | Maximum | Minimum | Gt | Lt ->
          Type.Packed.is_float type1 || Type.Packed.equal type1 (T Int64)
      in
      if supported && Type.Packed.equal type1 type2
      then Ok ()
      else
        Or_error.error_s
          [%message "infer_shape: Binary: type mismatch" ~op:(t : Shape.t t)]
    in
    { Shape.dims = dims1
    ; type_ =
        (match binary_op with
         | Add | Sub | Mul | Div | Maximum | Minimum -> type1
         | Eq | Gt | Lt -> T Bool)
    }
  | Select { mask; on_true; on_false } ->
    let%bind.Or_error () =
      match Shape.type_ mask with
      | T Bool -> Ok ()
      | T Float | T Float32 | T Bfloat16 | T Int64 ->
        Or_error.error_s
          [%message "infer_shape: Select: expected a boolean mask" ~op:(t : Shape.t t)]
    in
    if not (Shape.equal on_true on_false)
    then
      Or_error.error_s
        [%message "infer_shape: Select: branch mismatch" ~op:(t : Shape.t t)]
    else if Iarray.is_empty mask.dims || [%equal: int iarray] mask.dims on_true.dims
    then Ok on_true
    else
      Or_error.error_s [%message "infer_dims: Select: mask mismatch" ~op:(t : Shape.t t)]
  | Matmul
      { lhs = { dims = dims1; type_ = type1 }
      ; rhs = { dims = dims2; type_ = type2 }
      ; precision = _
      ; out_type
      } ->
    let%bind.Or_error type_ =
      if not (Type.Packed.equal type1 type2 && Type.Packed.is_float type1)
      then
        Or_error.error_s
          [%message "infer_shape: Matmul: type mismatch" ~op:(t : Shape.t t)]
      else (
        match Type.Packed.matmul_result ~input:type1 ~out_type with
        | None ->
          Or_error.error_s
            [%message "infer_shape: Matmul: unsupported output type" ~op:(t : Shape.t t)]
        | Some (`Native | `Bfloat16 | `Bfloat16_to_float32) ->
          Ok (Option.value out_type ~default:type1))
    in
    let%map.Or_error shape =
      Matmul_shape.create ~lhs:dims1 ~rhs:dims2
      |> Result.map_error ~f:(fun message ->
        Error.create_s [%message message ~op:(t : Shape.t t)])
    in
    { Shape.dims = shape.output; type_ }
  | Transpose { dims; type_ } ->
    let rank = Iarray.length dims in
    if rank < 2
    then
      Or_error.error_s
        [%message
          "infer_dims: Transpose: unsupported transpose dimensions" ~op:(t : Shape.t t)]
    else Ok { dims = Iarray.map (transpose_axes ~rank) ~f:(Iarray.get dims); type_ }
  | Permute { value = { dims; type_ }; axes } ->
    if [%equal: int iarray]
         (Iarray.sort axes ~compare:Int.compare)
         (Iarray.init (Iarray.length dims) ~f:Fn.id)
    then Ok { dims = Iarray.map axes ~f:(Iarray.get dims); type_ }
    else
      Or_error.error_s
        [%message "infer_dims: Permute: invalid permutation" ~op:(t : Shape.t t)]
  | Sum { value = { dims; type_ }; dims = axes; keep_dims }
  | Max { value = { dims; type_ }; dims = axes; keep_dims }
  | Min { value = { dims; type_ }; dims = axes; keep_dims } ->
    let%bind.Or_error () = require_numeric type_ in
    let%map.Or_error dims =
      match axes with
      | `All -> Ok (if keep_dims then Iarray.map dims ~f:(fun _ -> 1) else [::])
      | `Just axes ->
        let dims_length = Iarray.length dims in
        (* Validate bounds, then normalize negative dims, then reject duplicates - the
           duplicate check must run *after* normalization so that sign-aliased dims (e.g.
           0 and -rank on the same axis) are caught, not just literal repeats. *)
        let%bind.Or_error () =
          match
            Nonempty_list.for_all axes ~f:(fun dim ->
              dim < dims_length && dims_length + dim >= 0)
          with
          | true -> Ok ()
          | false ->
            Or_error.error_s
              [%message "infer_dims: dims out of bounds" ~op:(t : Shape.t t)]
        in
        let normalized_dims =
          Nonempty_list.map axes ~f:(fun dim ->
            if dim < 0 then dims_length + dim else dim)
        in
        let%map.Or_error () =
          if Nonempty_list.to_list normalized_dims
             |> List.contains_dup ~compare:Int.compare
          then
            Or_error.error_s
              [%message
                [%string
                  "infer_dims: %{Variants.to_name t}: duplicate reduction dimension"]
                  ~op:(t : Shape.t t)]
          else Ok ()
        in
        let axes = Nonempty_list.to_list normalized_dims |> Int.Set.of_list in
        if keep_dims
        then Iarray.mapi dims ~f:(fun index dim -> if Set.mem axes index then 1 else dim)
        else Iarray.filteri dims ~f:(fun index _dim -> not (Set.mem axes index))
    in
    { Shape.dims; type_ }
  | Broadcast { value = { dims = from_dims; type_ }; dims = to_dims } ->
    let%bind.Or_error () =
      if Iarray.for_all to_dims ~f:Int.is_non_negative
      then Ok ()
      else
        Or_error.error_s
          [%message "infer_dims: dims must be nonnegative" ~op:(t : Shape.t t)]
    in
    let%bind.Or_error () =
      if Iarray.length to_dims >= Iarray.length from_dims
      then Ok ()
      else
        Or_error.error_s
          [%message "infer_dims: can't broadcast to a larger rank" ~op:(t : Shape.t t)]
    in
    let%bind.Or_error () =
      let dims_padding_length = Iarray.length to_dims - Iarray.length from_dims in
      let padded_from_dims =
        Iarray.append (Iarray.init dims_padding_length ~f:(fun _ -> 1)) from_dims
      in
      if Iarray.zip_exn padded_from_dims to_dims
         |> Iarray.for_all ~f:(fun (from, to_) -> to_ = from || from = 1)
      then Ok ()
      else Or_error.error_s [%message "infer_dims: can't broadcast" ~op:(t : Shape.t t)]
    in
    Ok { Shape.dims = to_dims; type_ }
  | Reshape { value = { dims = from_dims; type_ }; dims = to_dims } ->
    let from_dims_elements = Iarray.fold from_dims ~init:1 ~f:( * ) in
    let%map.Or_error dims =
      match Iarray.count to_dims ~f:(fun dim -> dim = -1) with
      | 0 ->
        let to_dims_elements = Iarray.fold to_dims ~init:1 ~f:( * ) in
        if from_dims_elements <> to_dims_elements
        then Or_error.error_s [%message "infer_dims: can't reshape" ~op:(t : Shape.t t)]
        else Ok to_dims
      | 1 ->
        let length_without_unknown_dim =
          Iarray.filter to_dims ~f:(fun dim -> dim <> -1) |> Iarray.fold ~init:1 ~f:( * )
        in
        (match from_dims_elements % length_without_unknown_dim with
         | 0 ->
           let dims =
             Iarray.map to_dims ~f:(fun dim ->
               if dim = -1 then from_dims_elements / length_without_unknown_dim else dim)
           in
           Ok dims
         | _ ->
           Or_error.error_s
             [%message "infer_dims: no valid implicit dimension" ~op:(t : Shape.t t)])
      | _ ->
        Or_error.error_s
          [%message "infer_dims: more than one -1 in dims" ~op:(t : Shape.t t)]
    in
    { Shape.dims; type_ }
  | Slice { value = { dims; type_ }; dim; start; stop } ->
    let%bind.Or_error dim = normalize_dim dims dim in
    if start < 0 || stop < start || stop > dims.:(dim)
    then
      Or_error.error_s
        [%message "infer_shape: Slice: invalid interval" ~op:(t : Shape.t t)]
    else Ok { Shape.dims = Iarray.set dims dim (stop - start); type_ }
  | Concat { values = { dims; type_ } :: rest; dim } ->
    let%bind.Or_error dim = normalize_dim dims dim in
    let%map.Or_error size =
      List.fold_result rest ~init:dims.:(dim) ~f:(fun size shape ->
        let other = Shape.dims shape in
        if (not (Type.Packed.equal type_ (Shape.type_ shape)))
           || Iarray.length other <> Iarray.length dims
           || not (Iarray.for_alli other ~f:(fun i n -> i = dim || n = dims.:(i)))
        then
          Or_error.error_s
            [%message "infer_shape: Concat: incompatible shapes" ~op:(t : Shape.t t)]
        else if other.:(dim) > Int.max_value - size
        then
          Or_error.error_s
            [%message "infer_shape: Concat: dimension overflow" ~op:(t : Shape.t t)]
        else Ok (size + other.:(dim)))
    in
    { Shape.dims = Iarray.set dims dim size; type_ }
  | Update_slice { base; dim; start; update } ->
    let%bind.Or_error _ = update_bound ~base:base.dims ~dim ~update:update.dims in
    if Shape.equal start { dims = [::]; type_ = T Int64 }
       && Type.Packed.equal base.type_ update.type_
    then Ok base
    else
      Or_error.error_s
        [%message
          "infer_shape: Update_slice: expected scalar Int64 start and matching types"
            ~op:(t : Shape.t t)]
  | Gather { value = { dims; type_ }; dim; indices } ->
    let%bind.Or_error dim = normalize_dim dims dim in
    let%map.Or_error () = check_indices ~indices ~size:dims.:(dim) in
    { Shape.dims = replace_dims dims ~dim ~length:1 ~with_:indices.dims; type_ }
  | Index_add { base; dim; indices; updates } ->
    let%bind.Or_error dim = normalize_dim base.dims dim in
    let%bind.Or_error () = require_float base.type_ in
    let%bind.Or_error () = check_indices ~indices ~size:base.dims.:(dim) in
    let dims = replace_dims base.dims ~dim ~length:1 ~with_:indices.dims in
    if Shape.equal updates { base with dims }
    then Ok base
    else
      Or_error.error_s
        [%message "infer_shape: Index_add: invalid updates" ~op:(t : Shape.t t)]
  | Scatter_add { value = { dims; type_ }; dim; indices; size } ->
    let%bind.Or_error dim =
      normalize_scatter_dim ~updates:dims ~indices:indices.dims dim
    in
    let length = Iarray.length indices.dims in
    let%bind.Or_error () = require_float type_ in
    let%bind.Or_error () =
      if size < 0
         || not ([%equal: int iarray] (Iarray.sub dims ~pos:dim ~len:length) indices.dims)
      then
        Or_error.error_s
          [%message
            "infer_shape: Scatter_add: invalid updates or size" ~op:(t : Shape.t t)]
      else Ok ()
    in
    let%map.Or_error () = check_indices ~indices ~size in
    { Shape.dims = replace_dims dims ~dim ~length ~with_:[: size :]; type_ }
;;

let infer_shape_exn t = infer_shape t |> ok_exn

module Make_operators (M : sig
    type 'a op := 'a t
    type t [@@deriving sexp_of]

    val of_float : type_:Type.Precision.t -> float -> t
    val axis_size : unit -> int
    val indices : int iarray -> t
    val eval : t op -> t
    val shape : t -> Shape.t
  end) : Operators_intf.S with type t := M.t = struct
  let eval t =
    let op = map t ~f:M.shape in
    let expected = infer_shape_exn op in
    let out = M.eval t in
    let actual = M.shape out in
    if not (Shape.equal expected actual)
    then
      raise_s
        [%message
          "Incorrect operation result"
            (op : Shape.t t)
            (expected : Shape.t)
            (actual : Shape.t)];
    out
  ;;

  let cast value type_ = eval (Cast (value, T type_))

  (* Adding ones in Bfloat16 stops at 256. Widen before computing intermediate values and
     round only the result, consistently across backends and AD. *)
  let with_float32_intermediates value ~f =
    match (M.shape value).type_ with
    | T Bfloat16 -> cast (f (cast value Float32)) Bfloat16
    | T Float | T Float32 | T Int64 | T Bool -> f value
  ;;

  let neg a = eval (Unary (Neg, a))
  let sin a = eval (Unary (Sin, a))
  let cos a = eval (Unary (Cos, a))
  let sqrt a = eval (Unary (Sqrt, a))
  let exp a = eval (Unary (Exp, a))
  let log a = eval (Unary (Log, a))
  let sigmoid a = with_float32_intermediates a ~f:(fun x -> eval (Unary (Sigmoid, x)))
  let tanh a = eval (Unary (Tanh, a))
  let erf a = eval (Unary (Erf, a))
  let round_e4m3fn a = eval (Unary (Round_e4m3fn, a))
  let round_e5m2 a = eval (Unary (Round_e5m2, a))
  let add a b = eval (Binary (Add, a, b))
  let sub a b = eval (Binary (Sub, a, b))
  let mul a b = eval (Binary (Mul, a, b))
  let div a b = eval (Binary (Div, a, b))
  let maximum a b = eval (Binary (Maximum, a, b))
  let minimum a b = eval (Binary (Minimum, a, b))
  let eq a b = eval (Binary (Eq, a, b))
  let gt a b = eval (Binary (Gt, a, b))
  let lt a b = eval (Binary (Lt, a, b))
  let select ~mask ~on_true ~on_false = eval (Select { mask; on_true; on_false })

  module Parallel = struct
    let axis_size = M.axis_size
    let axis_index () = eval Axis_index
    let psum x = with_float32_intermediates x ~f:(fun x -> eval (Psum x))
    let pmean x = with_float32_intermediates x ~f:(fun x -> eval (Pmean x))
    let all_gather value = eval (All_gather { value; replicas = axis_size () })

    let psum_scatter x =
      with_float32_intermediates x ~f:(fun value ->
        eval (Psum_scatter { value; replicas = axis_size () }))
    ;;

    module Group = struct
      let check_axis axis =
        let expected = Mesh.Axis.replicas axis in
        let actual = axis_size () in
        if expected <> actual
        then
          raise_s
            [%message
              "Mesh does not match the global replica count"
                (expected : int)
                (actual : int)]
      ;;

      let axis_index ~axis () =
        check_axis axis;
        eval (Group_index axis)
      ;;

      let apply ~axis operation value =
        check_axis axis;
        eval (Grouped { axis; operation; value })
      ;;

      let psum ~axis x = with_float32_intermediates x ~f:(apply ~axis Sum)
      let pmean ~axis x = with_float32_intermediates x ~f:(apply ~axis Mean)

      let all_gather ?(replay_in_remat = false) ~axis x =
        apply ~axis (All_gather { replay_in_remat }) x
      ;;

      let psum_scatter ~axis x = with_float32_intermediates x ~f:(apply ~axis Sum_scatter)
      let ppermute ~axis ~targets x = apply ~axis (Permute targets) x

      let all_to_all ~axis ~split_axis ~concat_axis x =
        apply ~axis (All_to_all { split_axis; concat_axis }) x
      ;;
    end
  end

  let random_bits ~dims key = eval (Random_bits { key; dims })

  let matmul ?(precision = `Default) ?out_type lhs rhs =
    eval (Matmul { lhs; rhs; precision; out_type })
  ;;

  let transpose a = eval (Transpose a)
  let permute value ~axes = eval (Permute { value; axes })

  let sum ?(dims = `All) ?(keep_dims = false) value =
    with_float32_intermediates value ~f:(fun value ->
      eval (Sum { value; dims; keep_dims }))
  ;;

  let max ?(dims = `All) ?(keep_dims = false) value =
    eval (Max { value; dims; keep_dims })
  ;;

  let min ?(dims = `All) ?(keep_dims = false) value =
    eval (Min { value; dims; keep_dims })
  ;;

  let broadcast value ~dims = eval (Broadcast { value; dims })
  let reshape value ~dims = eval (Reshape { value; dims })
  let dims value = M.shape value |> Shape.dims

  (* Canonical axes let all backends and transformations index dimensions directly. *)
  let axis value dim = normalize_dim (dims value) dim |> ok_exn

  let argmax ?(keep_dims = false) value ~dim =
    eval (Argmax { value; dim = axis value dim; keep_dims })
  ;;

  let take_along_axis value ~dim ~indices =
    eval (Take_along_axis { value; dim = axis value dim; indices })
  ;;

  let scatter_add_along_axis value ~dim ~indices ~size =
    let dim = axis value dim in
    with_float32_intermediates value ~f:(fun value ->
      eval (Scatter_add_along_axis { value; dim; indices; size }))
  ;;

  let slice value ~dim ~start ~stop =
    eval (Slice { value; dim = axis value dim; start; stop })
  ;;

  let update_slice base ~dim ~start ~update =
    eval (Update_slice { base; dim = axis base dim; start; update })
  ;;

  let concat values ~dim =
    eval (Concat { values; dim = axis (Nonempty_list.hd values) dim })
  ;;

  let gather value ~dim ~indices = eval (Gather { value; dim = axis value dim; indices })

  let index_add base ~dim ~indices ~updates =
    eval (Index_add { base; dim = axis base dim; indices; updates })
  ;;

  let scatter_add value ~dim ~indices ~size =
    let dim =
      normalize_scatter_dim ~updates:(dims value) ~indices:(dims indices) dim |> ok_exn
    in
    with_float32_intermediates value ~f:(fun value ->
      eval (Scatter_add { value; dim; indices; size }))
  ;;

  module O = struct
    let ( ~- ) = neg
    let ( + ) = add
    let ( - ) = sub
    let ( * ) = mul
    let ( / ) = div
    let ( = ) = eq
    let ( > ) = gt
    let ( < ) = lt
  end

  let scalar_like value x =
    let type_ = Type.Packed.float_exn (M.shape value).type_ in
    M.of_float ~type_ x
  ;;

  let scale value float =
    O.(value * broadcast (scalar_like value float) ~dims:(dims value))
  ;;

  module For_backend = struct
    let custom ~primitive ~operands = eval (Custom { primitive; operands })

    let scaled_fp8 ~round x ~factor =
      (* XLA recognizes the Float32 inverse scale followed by a Bfloat16 cast as
         dequantization. A cast between rounding and scaling prevents fusion. *)
      let rounded = round (scale (cast x Float32) factor) in
      cast (scale rounded (1. /. factor)) Bfloat16
    ;;

    let scaled_e4m3fn = scaled_fp8 ~round:round_e4m3fn
    let scaled_e5m2 = scaled_fp8 ~round:round_e5m2
    let fp8_pullback value ~format ~scale = eval (Fp8_pullback { value; format; scale })
    let soft_cap input ~limit ~part = eval (Soft_cap { input; limit; part })
    let online_log_softmax x = eval (Online_log_softmax x)

    let quartet_linear ~key ~weight ~pass input =
      eval (Quartet_linear { input; weight; key; pass })
    ;;

    let fused_qkv qkv ~cos ~sin ~eps ~query_scale ~pass =
      eval (Fused_qkv { qkv; cos; sin; eps; query_scale; pass })
    ;;

    let fused_attention qkv ~seed ~rate ~window ~pass =
      eval (Fused_attention { qkv; seed; rate; window; pass })
    ;;

    let fused_grouped_attention op = eval (Fused_grouped_attention op)

    let fused_layer_norm input ~kind ~weight ~eps ~pass =
      eval (Fused_layer_norm { input; weight; eps; kind; pass })
    ;;

    let ragged_dot ~lhs ~rhs ~ids ~groups ~mode =
      eval (Ragged_dot { lhs; rhs; ids; groups; mode })
    ;;
  end

  let divide_by_count sum ~input ~axes ~correction =
    (* An empty batch can make the input and output lengths both zero. Count elements in
       one reduction slice directly, after [sum] validates the axes. *)
    let shape = dims input in
    let count =
      match axes with
      | `All -> Iarray.fold shape ~init:1 ~f:( * )
      | `Just axes ->
        Nonempty_list.fold axes ~init:1 ~f:(fun n i -> n * shape.:(axis input i))
    in
    let divisor =
      match correction with
      | true -> Int.max 0 (count - 1)
      | false -> count
    in
    let divisor = scalar_like sum (Int.to_float divisor) in
    O.(sum / broadcast divisor ~dims:(dims sum))
  ;;

  let mean ?dims:(axes = `All) ?keep_dims value =
    let (_ : Type.Precision.t) = Type.Packed.float_exn (M.shape value).type_ in
    with_float32_intermediates value ~f:(fun value ->
      sum ~dims:axes ?keep_dims value
      |> divide_by_count ~input:value ~axes ~correction:false)
  ;;

  let var ?dims:(axes = `All) ?keep_dims ?(correction = true) value =
    with_float32_intermediates value ~f:(fun value ->
      let mean = mean ~dims:axes ~keep_dims:true value |> broadcast ~dims:(dims value) in
      let diff = O.(value - mean) in
      sum ~dims:axes ?keep_dims O.(diff * diff)
      |> divide_by_count ~input:value ~axes ~correction)
  ;;

  let std ?dims ?keep_dims ?correction value =
    var ?dims ?keep_dims ?correction value |> sqrt
  ;;

  let gelu x =
    let one = broadcast (scalar_like x 1.) ~dims:(dims x) in
    let cdf = scale (add one (erf (scale x (1. /. Float.sqrt 2.)))) 0.5 in
    mul x cdf
  ;;

  let silu x = mul x (sigmoid x)

  let normalize ~logarithmic ~dim value =
    let shape = M.shape value in
    let (_ : Type.Precision.t) = Type.Packed.float_exn shape.type_ in
    let dims = `Just (Nonempty_list.singleton dim) in
    match Iarray.mem shape.dims 0 ~equal:Int.equal with
    | true ->
      (* Check the axis and element type without materializing a reduction or broadcasting
         into an empty dimension. *)
      ignore (infer_shape_exn (Max { value = shape; dims; keep_dims = true }) : Shape.t);
      value
    | false ->
      let expand x = broadcast x ~dims:shape.dims in
      let peak = max value ~dims ~keep_dims:true |> expand in
      let shifted = sub value peak in
      let weights = exp shifted in
      let total = sum weights ~dims ~keep_dims:true in
      (match logarithmic with
       | false -> div weights (expand total)
       | true -> sub shifted (expand (log total)))
  ;;

  let softmax ~dim value = normalize ~logarithmic:false ~dim value
  let log_softmax value ~dim = normalize ~logarithmic:true ~dim value

  let logsumexp ?dims:(axes = `All) ?(keep_dims = false) value =
    let shape = M.shape value in
    let (_ : Type.Precision.t) = Type.Packed.float_exn shape.type_ in
    match Iarray.mem shape.dims 0 ~equal:Int.equal with
    | true ->
      (* Both reductions give negative infinity with zero tangent on empty slices.
         Differentiating [log (sum (exp x))] would divide by the empty sum. *)
      max value ~dims:axes ~keep_dims
    | false ->
      (* A slice containing positive infinity or only negative infinities needs no shift.
         Subtracting an infinite maximum would introduce a NaN. *)
      let peak = max value ~dims:axes ~keep_dims:true in
      let fill x = broadcast (scalar_like value x) ~dims:(dims peak) in
      let finite = lt (maximum peak (neg peak)) (fill Float.infinity) in
      let shift = select ~mask:finite ~on_true:peak ~on_false:(fill 0.) in
      let shifted = sub value (broadcast shift ~dims:shape.dims) in
      let total = log (sum (exp shifted) ~dims:axes ~keep_dims) in
      let shift =
        match keep_dims with
        | true -> shift
        | false -> reshape shift ~dims:(dims total)
      in
      add total shift
  ;;

  let argsort ?(descending = false) value ~dim =
    eval (Argsort { value; dim = axis value dim; descending })
  ;;

  let sort ?descending value ~dim =
    take_along_axis value ~dim ~indices:(argsort ?descending value ~dim)
  ;;

  let top_k ?(dim = -1) value ~k =
    let dim = axis value dim in
    let size = (dims value).:(dim) in
    if k < 0 || k > size
    then invalid_arg [%string "top_k: k = %{k#Int} is outside 0..%{size#Int}"];
    let indices = argsort value ~dim ~descending:true |> slice ~dim ~start:0 ~stop:k in
    ~values:(take_along_axis value ~dim ~indices), ~indices
  ;;

  let cumsum x ~dim =
    let dim = axis x dim in
    if Type.Packed.equal (M.shape x).type_ (T Bool)
    then invalid_arg "cumsum: expected a numeric tensor";
    let size = (dims x).:(dim) in
    (* After each round the accumulated width doubles. Keeping the prefix intact also
       avoids introducing a synthetic zero of the wrong precision. *)
    let rec loop x width =
      if width >= size
      then x
      else (
        let prefix = slice x ~dim ~start:0 ~stop:width in
        let prev = slice x ~dim ~start:0 ~stop:(size - width) in
        let tail = slice x ~dim ~start:width ~stop:size in
        let x = concat [ prefix; add prev tail ] ~dim in
        if width >= size - width then x else loop x (2 * width))
    in
    loop x 1
  ;;

  let pad x ~padding =
    let shape = M.shape x in
    let rank = Iarray.length shape.dims in
    let pairs = Iarray.length padding in
    if pairs <> rank
    then
      invalid_arg [%string "pad: expected %{rank#Int} pairs of widths, got %{pairs#Int}"];
    Iarray.iteri padding ~f:(fun dim (~before, ~after) ->
      if before < 0 || after < 0
      then
        invalid_arg
          [%string
            "pad: negative width on axis %{dim#Int} (before %{before#Int}, after \
             %{after#Int})"];
      if before > Int.max_value - shape.dims.:(dim) - after
      then invalid_arg [%string "pad: dimension overflow on axis %{dim#Int}"]);
    let zero =
      lazy
        (match shape.type_ with
         | T (Float | Float32 | Bfloat16) -> scalar_like x 0.
         | T Bool -> cast (M.of_float ~type_:Float 0.) Bool
         | T Int64 -> cast (M.of_float ~type_:Float 0.) Int64)
    in
    Iarray.foldi padding ~init:x ~f:(fun dim x (~before, ~after) ->
      let fill n = broadcast (Lazy.force zero) ~dims:(Iarray.set (dims x) dim n) in
      match before, after with
      | 0, 0 -> x
      | 0, n -> concat [ x; fill n ] ~dim
      | n, 0 -> concat [ fill n; x ] ~dim
      | n, m -> concat [ fill n; x; fill m ] ~dim)
  ;;

  module Window = struct
    type t =
      { size : int
      ; stride : int
      ; dilation : int
      }

    let create_exn ~op ~axis ~size ~stride ~dilation =
      let positive name value =
        if value <= 0
        then
          invalid_arg
            [%string "%{op}: %{axis} %{name} must be positive, got %{value#Int}"]
      in
      positive "window" size;
      positive "stride" stride;
      positive "dilation" dilation;
      { size; stride; dilation }
    ;;
  end

  let windows2d_exn
    ~op
    ~window:(~height, ~width)
    ~stride:(~height:sh, ~width:sw)
    ~dilation:(~height:dh, ~width:dw)
    =
    let rows =
      Window.create_exn ~op ~axis:"height" ~size:height ~stride:sh ~dilation:dh
    in
    let cols = Window.create_exn ~op ~axis:"width" ~size:width ~stride:sw ~dilation:dw in
    ~rows, ~cols
  ;;

  (* A two-dimensional index tensor inserts the output and window axes together. Its
     transpose automatically scatter-adds overlapping contributions. *)
  let windows x ~dim ~window:{ Window.size = window; stride; dilation } =
    let size = (dims x).:(dim) in
    let count =
      if size = 0 || window - 1 > (size - 1) / dilation
      then 0
      else 1 + ((size - 1 - ((window - 1) * dilation)) / stride)
    in
    if count > Int.max_value / window then invalid_arg "windows: index count overflow";
    let indices =
      M.indices
        (Iarray.init (count * window) ~f:(fun i ->
           (i / window * stride) + (i % window * dilation)))
      |> reshape ~dims:[: count; window :]
    in
    gather x ~dim ~indices
  ;;

  let show_dims shape = Sexp.to_string [%sexp (shape : int iarray)]

  let spatial_shape x ~op ~operand ~rank =
    let shape = M.shape x in
    if Iarray.length shape.dims <> rank
    then
      invalid_arg
        [%string
          "%{op}: expected rank %{rank#Int} %{operand}, got shape %{show_dims shape.dims}"];
    let (_ : Type.Precision.t) = Type.Packed.float_exn shape.type_ in
    shape
  ;;

  let kernel_shape x ~op ~kernel ~rank =
    let input = spatial_shape x ~op ~operand:"input" ~rank in
    let k = spatial_shape kernel ~op ~operand:"kernel" ~rank in
    if not (Type.Packed.equal input.type_ k.type_)
    then (
      let precision shape = Sexp.to_string [%sexp (shape.Shape.type_ : Type.Packed.t)] in
      invalid_arg
        [%string
          "%{op}: expected matching precisions, got input %{precision input} and kernel \
           %{precision k}"]);
    if input.dims.:(rank - 1) <> k.dims.:(rank - 2)
    then
      invalid_arg
        [%string
          "%{op}: input channels differ for input %{show_dims input.dims} and kernel \
           %{show_dims k.dims}"];
    k.dims
  ;;

  let windows2d x (~rows, ~cols) =
    x
    |> windows ~dim:1 ~window:rows
    |> windows ~dim:3 ~window:cols
    |> permute ~axes:[: 0; 1; 3; 2; 4; 5 :]
  ;;

  let project windows ~kernel ~spatial_rank =
    let kernel_shape = dims kernel in
    let outputs = kernel_shape.:(spatial_rank + 1) in
    let inputs =
      Iarray.sub kernel_shape ~pos:0 ~len:(spatial_rank + 1)
      |> Iarray.fold ~init:1 ~f:( * )
    in
    let rows = Iarray.sub (dims windows) ~pos:0 ~len:(spatial_rank + 1) in
    (* One product for all positions avoids broadcasting the kernel across batch and
       spatial axes in both the forward pass and its transpose. *)
    let count = Iarray.fold rows ~init:1 ~f:( * ) in
    matmul
      (reshape windows ~dims:[: count; inputs :])
      (reshape kernel ~dims:[: inputs; outputs :])
    |> reshape ~dims:(Iarray.append rows [: outputs :])
  ;;

  let no_padding = ~before:0, ~after:0

  let conv1d ?(stride = 1) ?(dilation = 1) ?(padding = no_padding) x ~kernel =
    let op = "conv1d" in
    let k = kernel_shape x ~op ~kernel ~rank:3 in
    let window = Window.create_exn ~op ~axis:"length" ~size:k.:(0) ~stride ~dilation in
    let x = pad x ~padding:[: no_padding; padding; no_padding :] in
    project (windows x ~dim:1 ~window) ~kernel ~spatial_rank:1
  ;;

  let conv2d
    ?(stride = ~height:1, ~width:1)
    ?(dilation = ~height:1, ~width:1)
    ?padding:(~height, ~width = ~height:no_padding, ~width:no_padding)
    x
    ~kernel
    =
    let op = "conv2d" in
    let k = kernel_shape x ~op ~kernel ~rank:4 in
    let windows =
      windows2d_exn ~op ~window:(~height:k.:(0), ~width:k.:(1)) ~stride ~dilation
    in
    let x = pad x ~padding:[: no_padding; height; width; no_padding :] in
    project (windows2d x windows) ~kernel ~spatial_rank:2
  ;;

  let pool1d ~op ?stride x ~window =
    let (_ : Shape.t) = spatial_shape x ~op ~operand:"input" ~rank:3 in
    let stride = Option.value stride ~default:window in
    windows
      x
      ~dim:1
      ~window:(Window.create_exn ~op ~axis:"length" ~size:window ~stride ~dilation:1)
  ;;

  let pool2d ~op ?stride x ~window =
    let (_ : Shape.t) = spatial_shape x ~op ~operand:"input" ~rank:4 in
    let stride = Option.value stride ~default:window in
    windows2d x (windows2d_exn ~op ~window ~stride ~dilation:(~height:1, ~width:1))
  ;;

  let max_pool1d ?stride x ~window =
    max (pool1d ~op:"max_pool1d" ?stride x ~window) ~dims:(`Just [ 2 ])
  ;;

  let avg_pool1d ?stride x ~window =
    mean (pool1d ~op:"avg_pool1d" ?stride x ~window) ~dims:(`Just [ 2 ])
  ;;

  let max_pool2d ?stride x ~window =
    max (pool2d ~op:"max_pool2d" ?stride x ~window) ~dims:(`Just [ 3; 4 ])
  ;;

  let avg_pool2d ?stride x ~window =
    mean (pool2d ~op:"avg_pool2d" ?stride x ~window) ~dims:(`Just [ 3; 4 ])
  ;;
end
