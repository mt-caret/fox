open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module X_shape = Openxla.Shape

module Config = struct
  type kind =
    | Layer
    | Rms
  [@@deriving sexp_of, compare, hash]

  type t =
    { kind : kind
    ; eps : float
    }
  [@@deriving sexp_of, compare, hash]
end

let name = function
  | Config.Layer -> "layer_norm"
  | Rms -> "rms_norm"
;;

let requires_cuda kind =
  invalid_arg [%string "Fox.fused_%{name kind}: requires a CUDA jit"]
;;

type pass =
  | Forward
  | Tangent
  | Backward of [ `Input | `Weight ]

let infer pass ({ kind; eps } : Config.t) (operands : Shape.t iarray) =
  let invalid reason =
    Or_error.error_s
      [%message [%string "fused_%{name kind}: %{reason}"] (operands : Shape.t iarray)]
  in
  let eps = Float32.to_float (Float32.of_float eps) in
  if Iarray.length operands < 2
  then invalid "expected an input and a gain"
  else if not (Float.is_finite eps && Float.(eps > 0.))
  then invalid "eps must be finite and positive in Float32"
  else (
    let input = operands.:(0) in
    let weight = operands.:(1) in
    (* Reserve space for the masked lanes in the final TTIR tile. *)
    let elements =
      Iarray.fold input.dims ~init:1 ~f:(fun n dim ->
        if dim <= 0 || n > (0x7fff_ffff - 1024) / dim then 0 else n * dim)
    in
    let valid_width =
      match weight.dims with
      | [: width :] ->
        width >= 8
        && width <= 1024
        && width % 8 = 0
        && (not (Iarray.is_empty input.dims))
        && Iarray.last_exn input.dims = width
      | _ -> false
    in
    if not
         (elements > 0
          && valid_width
          && Type.Packed.equal weight.type_ (T Float32)
          && (Type.Packed.equal input.type_ (T Float32)
              || Type.Packed.equal input.type_ (T Bfloat16)))
    then
      invalid
        "expected a nonempty Float32 or Bfloat16 input with 32-bit offsets and a Float32 \
         gain matching its final axis (a multiple of 8 up to 1024)"
    else (
      let result = { input with type_ = T Bfloat16 } in
      match pass with
      | Forward ->
        if Iarray.length operands = 2 then Ok result else invalid "expected two operands"
      | Tangent ->
        (match operands with
         | [: _; _; dx; dw :] when Shape.equal dx input && Shape.equal dw weight ->
           Ok result
         | _ -> invalid "direction shape or type mismatch")
      | Backward wrt ->
        (match operands with
         | ([: _; _; dy :] | [: _; _; dy; _ :])
           when Shape.equal dy result
                && (Iarray.length operands = 3 || Shape.equal operands.:(3) input) ->
           Ok
             (match wrt with
              | `Input -> input
              | `Weight -> weight)
         | _ -> invalid "cotangent shape or type mismatch")))
;;

let source template ~name ~width ~height ~eps ~skip ~bf16 ~center =
  let f32 x = Printf.sprintf "%.9e" (Float32.to_float (Float32.of_float x)) in
  (* The normalization itself uses Float32 for both input formats. Round dx before adding
     an existing residual derivative, as with an explicit cast. *)
  let ~dtype, ~raw, ~extend, ~narrow, ~delta =
    match bf16 with
    | false -> ~dtype:"f32", ~raw:"%x", ~extend:"", ~narrow:"", ~delta:"%dx"
    | true ->
      ( ~dtype:"bf16"
      , ~raw:"%bits"
      , ~extend:"%x = arith.extf %bits : !input_tile to !tile"
      , ~narrow:"%rounded = arith.truncf %dx : !tile to !input_tile"
      , ~delta:"%rounded" )
  in
  let bindings =
    [ "$NAME", name
    ; "$LOAD", Layer_norm_sources.load
    ; "$TYPE", dtype
    ; "$RAW", raw
    ; "$EXTEND", extend
    ; "$NARROW", narrow
    ; "$DELTA", delta
    ; "$R", Int.to_string height
    ; "$W", Int.to_string width
    ; "$SCALE", f32 (1. /. Float.of_int width)
    ; "$EPS", f32 eps
    ; "$SKIP", Bool.to_string skip
    ; "$CENTER", Bool.to_string center
    ; "$C", Int.to_string (Int.ceil_pow2 width)
    ]
  in
  List.fold
    bindings
    ~init:(Layer_norm_sources.types ^ template)
    ~f:(fun ir (pattern, with_) -> String.substr_replace_all ir ~pattern ~with_)
;;

(* Forward mode can use ordinary XLA operations. Its transpose is implemented by the
   backward kernel below. *)
let tangent builder ~center ~input ~weight ~mean ~stdev ~dx ~dw ~rows ~width =
  let dims = [: rows; width :] in
  let expand v ~axis = X.broadcast_in_dim_iarray v ~dims ~axes:[: axis :] in
  let scale =
    X.scalar_f32 builder (F32.unbox (Float32.of_float (1. /. Float.of_int width)))
    |> X.broadcast_in_dim_iarray ~dims:[: rows :] ~axes:[::]
  in
  let avg x =
    X.reduce_sum_iarray x ~axes:[: 1 :] ~keep_dims:false |> X.mul scale |> expand ~axis:0
  in
  let input = X.convert input F32 in
  let dx = X.convert dx F32 in
  let stdev = expand stdev ~axis:0 in
  let z = X.div (X.sub (X.reshape_iarray input dims) (expand mean ~axis:0)) stdev in
  let dx = X.reshape_iarray dx dims in
  let dc =
    match center with
    | true -> X.sub dx (avg dx)
    | false -> dx
  in
  let dz = X.div (X.sub dc (X.mul z (avg (X.mul z dc)))) stdev in
  let result = X.add (X.mul dz (expand weight ~axis:1)) (X.mul z (expand dw ~axis:1)) in
  X.reshape_iarray (X.convert result BF16) (X_shape.dims_iarray (X.shape input))
;;

let lower pass ({ kind; eps } : Config.t) (context : Fox_jit.Primitive.context) =
  (match context.target with
   | `Cpu | `Plugin _ -> requires_cuda kind
   | `Cuda _ -> ());
  let builder = context.builder in
  let operands = context.operands in
  let input = operands.:(0) in
  let weight = operands.:(1) in
  let center =
    match kind with
    | Layer -> true
    | Rms -> false
  in
  let shape = X.shape input in
  (* This selects the actual pointer width in the Triton module. *)
  let bf16 =
    match X_shape.element_type shape with
    | BF16 -> true
    | F32 -> false
    | F16 | F64 | Pred | S8 | U8 | S16 | U16 | S32 | S64 ->
      invalid_arg "Fox_nn: expected Bfloat16 or Float32 normalization input"
  in
  let dims = X_shape.dims_iarray shape in
  let width = Iarray.last_exn dims in
  let rows = X_shape.num_elements shape / width in
  (* Each warp owns two complete rows. For RMSNorm, grouping four warps per program also
     reduces the number of partial gain gradients by a factor of four. Smaller tiles
     handle row counts that do not divide evenly. *)
  let ~height, ~num_warps =
    match kind with
    | Rms when rows % 8 = 0 -> ~height:8, ~num_warps:4
    | Layer | Rms -> ~height:(if rows % 2 = 0 then 2 else 1), ~num_warps:1
  in
  let call ~suffix ~template ~skip ~results operands =
    let name = [%string "%{name kind}_%{suffix}"] in
    X.unsafe_triton_call
      ~name
      ~ir:(source template ~name ~width ~height ~eps ~skip ~bf16 ~center)
      ~grid:(~x:(rows / height), ~y:1, ~z:1)
      ~num_warps
      ~num_stages:1
      ~results
      operands
  in
  (* The pure calls for the primal and gradients share the same inputs. XLA eliminates
     duplicates while respecting explicit checkpoint barriers. *)
  let ~output, ~mean, ~stdev =
    let stat = X_shape.create_iarray F32 [: rows :] in
    match
      call
        ~suffix:"forward"
        ~template:Layer_norm_sources.forward
        ~skip:false
        ~results:[: X_shape.create_iarray BF16 dims; stat; stat :]
        [: input; weight :]
    with
    | [: output; mean; stdev :] -> ~output, ~mean, ~stdev
    | _ -> assert false
  in
  match pass with
  | Forward -> output
  | Tangent ->
    let dx = operands.:(2) in
    let dw = operands.:(3) in
    tangent builder ~center ~input ~weight ~mean ~stdev ~dx ~dw ~rows ~width
  | Backward wrt ->
    let cotangent = operands.:(2) in
    let skip = if Iarray.length operands = 4 then Some operands.:(3) else None in
    let partial = X_shape.create_iarray F32 [: rows / height; width :] in
    (* Without a residual the skip load is statically masked off. Reuse an existing
       pointer instead of materializing a full tensor of zeros. *)
    let residual = Option.value skip ~default:input in
    (match
       call
         ~suffix:"backward"
         ~template:Layer_norm_sources.backward
         ~skip:(Option.is_some skip)
         ~results:[: shape; partial :]
         [: input; weight; cotangent; mean; stdev; residual :]
     with
     | [: dx; partial_dw :] ->
       (match wrt with
        | `Input -> dx
        | `Weight -> X.reduce_sum_iarray partial_dw ~axes:[: 0 :] ~keep_dims:false)
     | _ -> assert false)
;;

let declare pass ~name ~jvp ~pullback =
  Primitive.declare
    ~name
    (module Config)
    ~infer:(infer pass)
    [: Implements (Primitive.eager, fun { kind; eps = _ } _ -> requires_cuda kind)
     ; Implements (Fox_jit.Primitive.backend, lower pass)
     ; Primitive.jvp jvp
     ; pullback
    :]
;;

let derivative pass ~name:op =
  let unsupported ({ kind; eps = _ } : Config.t) =
    let name = name kind in
    invalid_arg [%string "Fox.fused_%{name}: use %{name} for higher derivatives"]
  in
  declare
    pass
    ~name:op
    ~jvp:(fun config ~operands:_ ~primal:_ ~tangents:_ -> unsupported config)
    ~pullback:
      (Primitive.vjp (fun config ~operands:_ ~active:_ ~cotangent:_ -> unsupported config))
;;

let push = derivative Tangent ~name:"Fox_nn.normalization_tangent"
let input_gradient = derivative (Backward `Input) ~name:"Fox_nn.normalization_dx"
let weight_gradient = derivative (Backward `Weight) ~name:"Fox_nn.normalization_dw"

let jvp static ~operands ~primal:_ ~tangents =
  let direction i =
    Option.value_or_thunk tangents.:(i) ~default:(fun () ->
      let x = operands.:(i) in
      Value.broadcast (Value.scalar_like x 0.) ~dims:(Value.dims x))
  in
  Primitive.call
    push
    ~static
    ~operands:(Iarray.append operands [: direction 0; direction 1 :])
;;

let vjp static ~operands ~active ~cotangent ~accumulated =
  (* Both gradients use the same residual input so XLA can share a single backward kernel.
     Only the input gradient consumes the existing contribution. *)
  let suffix =
    match accumulated with
    | None -> [: cotangent :]
    | Some skip -> [: cotangent; skip :]
  in
  let operands = Iarray.append operands suffix in
  let gradient op ~active =
    if active then Some (Primitive.call op ~static ~operands) else None
  in
  [: gradient input_gradient ~active:active.:(0)
   ; gradient weight_gradient ~active:active.:(1)
  :]
;;

let forward =
  declare
    Forward
    ~name:"Fox_nn.normalization"
    ~jvp
    ~pullback:(Primitive.accumulating_vjp ~operand:0 vjp)
;;
