open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module Shape = Openxla.Shape

(* Validate the actual operands before generating pointer arithmetic, even if the caller
   supplies a hand-built expression through [xla_callable]. *)
let operand_shape operand : Fox_core.Shape.t =
  let shape = X.shape operand in
  let type_ : Type.Packed.t =
    match Shape.element_type shape with
    | BF16 -> T Bfloat16
    | F32 -> T Float32
    | _ -> invalid_arg "Fox.fused_qkv: unexpected OpenXLA operand type"
  in
  { dims = Shape.dims_iarray shape; type_ }
;;

let lower qkv ~cos ~sin ~eps ~query_scale ~pass =
  let dims =
    Op.Fused_qkv { qkv; cos; sin; eps; query_scale; pass }
    |> Op.map ~f:operand_shape
    |> Op.infer_shape_exn
    |> Fox_core.Shape.dims
  in
  let time = dims.:(1) in
  let heads = dims.:(3) in
  let depth = dims.:(4) in
  let half = depth / 2 in
  (* One warp owns two adjacent query/key rows and one value row from a single position.
     Even when the number of heads is odd, no warp crosses a token. *)
  let ~name, ~transform, ~direction, ~real, ~imag =
    match pass with
    | `Forward ->
      ( ~name:"qkv_forward"
      , ~transform:Qkv_sources.rotate
      , ~direction:None
      , ~real:"%u"
      , ~imag:"%v" )
    | `Tangent dx ->
      ( ~name:"qkv_tangent"
      , ~transform:(Qkv_sources.tangent ^ Qkv_sources.rotate)
      , ~direction:(Some dx)
      , ~real:"%du"
      , ~imag:"%dv" )
    | `Backward dy ->
      ( ~name:"qkv_backward"
      , ~transform:Qkv_sources.backward
      , ~direction:(Some dy)
      , ~real:""
      , ~imag:"" )
  in
  let ~operands, ~extra, ~load, ~values =
    match direction with
    | None -> ~operands:[: qkv; cos; sin :], ~extra:"", ~load:"", ~values:"%input"
    | Some v ->
      ( ~operands:[: qkv; cos; sin; v :]
      , ~extra:"%direction: !tt.ptr<bf16> {tt.divisibility = 16 : i32},"
      , ~load:Qkv_sources.direction
      , ~values:"%direction" )
  in
  let f32 x = Printf.sprintf "%.9e" (Float32.to_float (Float32.of_float x)) in
  let bindings =
    [ "$NAME", name
    ; "$DIRECTION", extra
    ; "$LOAD", load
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
      ~name
      ~ir
      ~grid:(~x:(dims.:(0) * time * heads), ~y:1, ~z:1)
      ~num_warps:1
      ~num_stages:1
      ~results:[: X.shape qkv :]
      operands
  with
  | [: y :] -> y
  | _ -> assert false
;;
