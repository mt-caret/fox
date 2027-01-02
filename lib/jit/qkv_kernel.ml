open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module Shape = Openxla.Shape

(* The V cotangent is already present in the output of cuDNN's pullback. Only overwrite a
   direct private result. A borrowed argument, a view, or an intermediate with any other
   consumer could force XLA to copy a full QKV buffer. *)
let reusable (expr : _ Expr.t) =
  let gradients = Hash_set.create (module Expr.Var) in
  let uses = Hashtbl.create (module Expr.Var) in
  let count = function
    | Expr.Atom.Var v -> Hashtbl.incr uses v
    | Value _ -> ()
  in
  List.iter expr.equations ~f:(fun { var; op } ->
    List.iter (Op.to_list op) ~f:count;
    match op with
    | Fused_attention { qkv = _; seed = _; rate = _; window = _; pass = `Backward _ } ->
      Hash_set.add gradients var
    | _ -> ());
  List.iter expr.regions ~f:(fun region -> List.iter region.operands ~f:count);
  Nonempty_list.iter expr.return_vals ~f:count;
  List.fold expr.equations ~init:Expr.Var.Set.empty ~f:(fun outputs { var; op } ->
    match op with
    | Fused_qkv
        { qkv = _; cos = _; sin = _; eps = _; query_scale = _; pass = `Backward (Var dy) }
      when Hash_set.mem gradients dy && Hashtbl.find_exn uses dy = 1 ->
      Set.add outputs var
    | _ -> outputs)
;;

(* Validate the actual operands before generating pointer arithmetic, even if the caller
   supplies a hand-built expression through [xla_callable]. *)
let operand_shape operand : Fox_core.Shape.t =
  let shape = X.shape operand in
  let type_ : Type.Packed.t =
    match Shape.element_type shape with
    | BF16 -> T Bfloat16
    | F32 -> T Float32
    | F16 | F64 | Pred | S8 | U8 | S16 | U16 | S32 | S64 ->
      invalid_arg "Fox.fused_qkv: unexpected OpenXLA operand type"
  in
  { dims = Shape.dims_iarray shape; type_ }
;;

let lower qkv ~reuse ~cos ~sin ~eps ~query_scale ~pass =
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
  let ~aliases, ~copy =
    match pass, reuse with
    | `Backward _, true ->
      (* The result aliases operand 3 throughout the call. Keep V in place. A single warp
         reads both halves of each Q/K row before updating them. *)
      ~aliases:[: { X.parameter = 3; output = 0 } :], ~copy:""
    | _ -> ~aliases:[::], ~copy:Qkv_sources.copy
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
      ~results:[: X.shape qkv :]
      operands
  with
  | [: y :] -> y
  | _ -> assert false
;;

let%expect_test "only the private attention gradient can be reused" =
  let show use =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 1; 64; 3; 6; 128 :]; type_ = T Bfloat16 }
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let dy = Value.broadcast (Value.scalar_like x 1.) ~dims:[: 1; 64; 6; 128 :] in
        let packed =
          match use with
          | `Borrowed -> x
          | `Private | `Returned | `Shared | `Captured ->
            Value.For_backend.fused_attention
              x
              ~seed:(Value.of_i64 #0L)
              ~rate:0.
              ~window:None
              ~pass:(`Backward dy)
        in
        let table n =
          Tensor.Typed.create Float32 ~dims:[: 64; 64 :] n |> Value.of_typed_tensor
        in
        let gradient =
          Value.For_backend.fused_qkv
            x
            ~cos:(table 1.s)
            ~sin:(table 0.s)
            ~eps:0x1p-23
            ~query_scale:1.25
            ~pass:(`Backward packed)
        in
        let value =
          match use with
          | `Borrowed | `Private -> x
          | `Returned -> packed
          | `Shared -> Value.neg packed
          | `Captured ->
            Private.Control_flow.cond
              { predicate = Value.of_tensor (Tensor.of_lit Bool true)
              ; inputs = []
              ; on_true = (fun _ -> [ packed ])
              ; on_false = (fun _ -> [ x ])
              }
            |> List.hd_exn
        in
        ~value, ~gradient)
    in
    let reused = Set.length (reusable expr) in
    print_s [%message (reused : int)]
  in
  show `Private;
  [%expect {| (reused 1) |}];
  show `Borrowed;
  [%expect {| (reused 0) |}];
  show `Returned;
  [%expect {| (reused 0) |}];
  show `Shared;
  [%expect {| (reused 0) |}];
  show `Captured;
  [%expect {| (reused 0) |}]
;;
