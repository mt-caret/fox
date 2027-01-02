open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module Jit = Fox_jit.Primitive

module Config = struct
  type t =
    { eps : float
    ; query_scale : float
    }
  [@@deriving compare, hash, sexp_of]
end

let direction_slot = 3

let infer pass ({ eps; query_scale } : Config.t) (operands : Shape.t iarray) =
  let invalid message =
    Or_error.error_s [%message (message : string) (operands : Shape.t iarray)]
  in
  let count =
    match pass with
    | `Forward -> 3
    | `Tangent | `Backward -> 4
  in
  if Iarray.length operands <> count
  then invalid "Expected packed QKV, cosine, sine and a direction only for derivatives"
  else (
    let qkv = operands.:(0) in
    (* The kernel uses signed 32-bit offsets. No masked lanes or padding. *)
    let elements =
      Iarray.fold qkv.dims ~init:1 ~f:(fun n dim ->
        if dim <= 0 || n > 0x7fff_ffff / dim then 0 else n * dim)
    in
    let f32 x = Float32.to_float (Float32.of_float x) in
    match qkv.type_, qkv.dims with
    | T Bfloat16, [: _; time; 3; _; depth :]
      when elements > 0 && depth >= 8 && depth <= 256 && Int.is_pow2 depth ->
      let table = { Shape.dims = [: time; depth / 2 :]; type_ = T Float32 } in
      if not (Shape.equal operands.:(1) table && Shape.equal operands.:(2) table)
      then invalid "Expected Float32 sine and cosine tables of shape [time, depth / 2]"
      else if not (Float.is_finite (f32 eps) && Float.(f32 eps > 0.))
      then invalid "eps must be finite and positive in Float32"
      else if not (Float.is_finite (f32 query_scale))
      then invalid "query_scale must be finite in Float32"
      else (
        match pass with
        | `Forward -> Ok qkv
        | `Tangent | `Backward ->
          if Shape.equal operands.:(direction_slot) qkv
          then Ok qkv
          else invalid "The direction must match the packed QKV shape and type")
    | T (Bfloat16 | Float | Float32 | Int64 | Bool), _ ->
      invalid
        "Expected nonempty BF16 [batch, time, 3, heads, depth] with at most 2^31 - 1 \
         elements and power-of-two depth from 8 through 256")
;;

(* Check the actual OpenXLA operands again before generating pointer arithmetic.
   [xla_callable] accepts hand-built expressions. *)
let operand_shape operand : Shape.t =
  let shape = X.shape operand in
  let type_ : Type.Packed.t =
    match Openxla.Shape.element_type shape with
    | BF16 -> T Bfloat16
    | F32 -> T Float32
    | F64 | S32 | S64 | Pred | S8 | U8 | S16 | U16 | F16 ->
      invalid_arg "Fox.fused_qkv: unexpected OpenXLA operand type"
  in
  { dims = Openxla.Shape.dims_iarray shape; type_ }
;;

(* The packed attention pullback has already written V. Reuse it only when its result
   flows directly to this one backward operand. *)
let reuse pass ~unique_producer =
  match pass with
  | `Forward | `Tangent -> false
  | `Backward ->
    Option.exists (unique_producer direction_slot) ~f:Fused_attention.is_packed_gradient
;;

let requires_cuda () = invalid_arg "Fox.fused_qkv: requires a CUDA jit"

let lower pass ({ eps; query_scale } as config : Config.t) (context : Jit.context) =
  (match context.target with
   | `Cpu | `Plugin _ -> requires_cuda ()
   | `Cuda _ -> ());
  let operands = context.operands in
  let dims =
    infer pass config (Iarray.map operands ~f:operand_shape)
    |> Or_error.ok_exn
    |> Shape.dims
  in
  let time = dims.:(1) in
  let heads = dims.:(3) in
  let depth = dims.:(4) in
  let half = depth / 2 in
  (* One warp owns two adjacent query/key rows and one value row from a single position.
     Even when the number of heads is odd, no warp crosses a token. *)
  let ~name, ~transform, ~real, ~imag =
    match pass with
    | `Forward ->
      ~name:"qkv_forward", ~transform:Qkv_sources.rotate, ~real:"%u", ~imag:"%v"
    | `Tangent ->
      ( ~name:"qkv_tangent"
      , ~transform:(Qkv_sources.tangent ^ Qkv_sources.rotate)
      , ~real:"%du"
      , ~imag:"%dv" )
    | `Backward ->
      ~name:"qkv_backward", ~transform:Qkv_sources.backward, ~real:"", ~imag:""
  in
  let ~extra, ~load, ~values =
    match pass with
    | `Forward -> ~extra:"", ~load:"", ~values:"%input"
    | `Tangent | `Backward ->
      ( ~extra:"%direction: !tt.ptr<bf16> {tt.divisibility = 16 : i32},"
      , ~load:Qkv_sources.direction
      , ~values:"%direction" )
  in
  let ~aliases, ~copy =
    if reuse pass ~unique_producer:context.unique_producer
    then
      (* A single warp reads both halves of each Q/K row before updating them. *)
      ~aliases:[: { X.parameter = direction_slot; output = 0 } :], ~copy:""
    else ~aliases:[::], ~copy:Qkv_sources.copy
  in
  let f32 x = Printf.sprintf "%.9e" (Float32.to_float (Float32.of_float x)) in
  let bindings =
    [ "$NAME", name
    ; "$DIRECTION", extra
    ; "$LOAD", load
    ; "$COPY", copy
    ; "$VALUES", values
    ; "$TRANSFORM", transform
    ; "$REAL", real
    ; "$IMAG", imag
    ; "$TIME", Int.to_string time
    ; "$HEADS", Int.to_string heads
    ; "$DEPTH", Int.to_string depth
    ; "$STRIDE", Int.to_string (3 * heads * depth)
    ; "$QKEND", Int.to_string (2 * heads * depth)
    ; "$K", Int.to_string half
    ; "$SCALE", f32 query_scale
    ; "$EPS", f32 eps
    ; "$INVERSE", f32 (1. /. Float.of_int depth)
    ; "$TWICE", f32 (2. *. Float.of_int depth)
    ]
  in
  let ir =
    List.fold bindings ~init:Qkv_sources.template ~f:(fun ir (pattern, with_) ->
      String.substr_replace_all ir ~pattern ~with_)
  in
  match
    X.unsafe_triton_call
      ~aliases
      ~name
      ~ir
      ~grid:(~x:(dims.:(0) * time * heads), ~y:1, ~z:1)
      ~num_warps:1
      ~num_stages:1
      ~results:[: X.shape operands.:(0) :]
      operands
  with
  | [: y :] -> y
  | _ -> assert false
;;

let declare pass ~name ~jvp ~vjp =
  Primitive.declare
    ~name
    (module Config)
    ~infer:(infer pass)
    [: Implements (Primitive.eager, fun _ _ -> requires_cuda ())
     ; Implements (Jit.backend, lower pass)
     ; Primitive.jvp jvp
     ; Primitive.vjp vjp
    :]
;;

let derivative pass ~name =
  let unsupported () =
    invalid_arg "Fox.fused_qkv: use rms_norm and Rotary.apply for higher derivatives"
  in
  declare
    pass
    ~name
    ~jvp:(fun _ ~operands:_ ~primal:_ ~tangents:_ -> unsupported ())
    ~vjp:(fun _ ~operands:_ ~active:_ ~cotangent:_ -> unsupported ())
;;

let tangent = derivative `Tangent ~name:"Fox_nn.fused_qkv_tangent"
let pullback = derivative `Backward ~name:"Fox_nn.fused_qkv_pullback"
let active_table () = invalid_arg "Fox.fused_qkv: cannot differentiate rotary tables"

let jvp static ~operands ~primal:_ ~tangents =
  if Option.is_some tangents.:(1) || Option.is_some tangents.:(2) then active_table ();
  let direction = Option.value_exn tangents.:(0) in
  Primitive.call tangent ~static ~operands:(Iarray.append operands [: direction :])
;;

let vjp static ~operands ~active ~cotangent =
  if active.:(1) || active.:(2) then active_table ();
  let gradient =
    Primitive.call pullback ~static ~operands:(Iarray.append operands [: cotangent :])
  in
  [: Some gradient; None; None :]
;;

let forward = declare `Forward ~name:"Fox_nn.fused_qkv" ~jvp ~vjp

let describe primitive =
  if Option.is_some (Primitive.matches forward primitive)
  then Some `Forward
  else if Option.is_some (Primitive.matches tangent primitive)
  then Some `Tangent
  else if Option.is_some (Primitive.matches pullback primitive)
  then Some `Backward
  else None
;;
