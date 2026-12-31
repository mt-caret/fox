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
    | _ -> invalid_arg "Fox.fused_qkv: unexpected OpenXLA operand type"
  in
  { dims = Shape.dims_iarray shape; type_ }
;;

let specialize template ~time ~heads ~depth ~eps ~query_scale bindings =
  let f32 x = Printf.sprintf "%.9e" (Float32.to_float (Float32.of_float x)) in
  let shared =
    [ "$TIME", Int.to_string time
    ; "$HEADS", Int.to_string heads
    ; "$DEPTH", Int.to_string depth
    ; "$STRIDE", Int.to_string (3 * heads * depth)
    ; "$K", Int.to_string (depth / 2)
    ; "$SCALE", f32 query_scale
    ; "$EPS", f32 eps
    ; "$INVERSE", f32 (1. /. Float.of_int depth)
    ; "$TWICE", f32 (2. *. Float.of_int depth)
    ]
  in
  List.fold (bindings @ shared) ~init:template ~f:(fun ir (pattern, with_) ->
    String.substr_replace_all ir ~pattern ~with_)
;;

let dimensions qkv ~cos ~sin ~eps ~query_scale ~pass =
  Op.Fused_qkv { qkv; cos; sin; eps; query_scale; pass }
  |> Op.map ~f:operand_shape
  |> Op.infer_shape_exn
  |> Fox_core.Shape.dims
;;

let lower qkv ~reuse ~cos ~sin ~eps ~query_scale ~pass =
  let dims = dimensions qkv ~cos ~sin ~eps ~query_scale ~pass in
  let time = dims.:(1) in
  let heads = dims.:(3) in
  let depth = dims.:(4) in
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
  let ir =
    specialize
      Qkv_sources.template
      ~time
      ~heads
      ~depth
      ~eps
      ~query_scale
      [ "$PROJECT", Qkv_sources.project
      ; "$NAME", name
      ; "$DIRECTION", extra
      ; "$LOAD", load
      ; "$COPY", copy
      ; "$VALUES", values
      ; "$TRANSFORM", transform
      ; "$ROWS", "2"
      ; "$REAL", real
      ; "$IMAG", imag
      ; "$QKEND", Int.to_string (2 * heads * depth)
      ]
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

let supports_gradient_packing ~rows ~time ~heads ~depth =
  match rows, time, heads, depth with
  | (8192 | 16384), 2048, 4, (64 | 128) | 16384, 2048, 6, 128 -> true
  | _ -> false
;;

let dual_program ~rows ~time ~heads ~depth ~eps ~query_scale =
  let store ~index ~offset ~cols =
    Qkv_sources.store
    |> String.substr_replace_all ~pattern:"$PART" ~with_:index
    |> String.substr_replace_all ~pattern:"$OFFSET" ~with_:offset
    |> String.substr_replace_all ~pattern:"$COLUMNS" ~with_:cols
  in
  let stores =
    store ~index:"0" ~offset:"lo" ~cols:"cols"
    ^ store ~index:"1" ~offset:"hi" ~cols:"cols1"
  in
  let project =
    String.substr_replace_all Qkv_sources.project ~pattern:"$LOAD" ~with_:""
  in
  specialize
    Qkv_sources.dual
    ~time
    ~heads
    ~depth
    ~eps
    ~query_scale
    [ "$PROJECT", project
    ; "$STORE", stores
    ; "$LOAD", Qkv_sources.direction
    ; "$TRANSFORM", Qkv_sources.backward
    ; "$ROWS", "32"
    ; "$N", Int.to_string rows
    ; "$QK", Int.to_string (2 * heads)
    ]
;;

let packed_gradient qkv ~cos ~sin ~eps ~query_scale ~dy ~scale =
  let dims = dimensions qkv ~cos ~sin ~eps ~query_scale ~pass:(`Backward dy) in
  let time = dims.:(1) in
  let heads = dims.:(3) in
  let depth = dims.:(4) in
  let rows = dims.:(0) * time in
  (* Each block writes both halves of a full head over 32 adjacent tokens. The supported
     shapes also bound the kernel's offsets to 32 bits. *)
  if not (supports_gradient_packing ~rows ~time ~heads ~depth)
  then invalid_arg "Fox: unsupported QKV gradient layout";
  Fp8_layout.check_scale scale;
  let ir = dual_program ~rows ~time ~heads ~depth ~eps ~query_scale in
  Fp8_layout.layouts
    ~tokens:rows
    ~channels:(3 * heads * depth)
    ~tile_rows:32
    ~run:(fun ~results ->
      X.unsafe_triton_call
        ~name:"qkv_dual"
        ~ir
        ~grid:(~x:(3 * heads), ~y:(rows / 32), ~z:1)
        ~num_warps:16
        ~num_stages:1
        ~results
        [: qkv; cos; sin; dy; scale :])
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
          | `Private | `Returned | `Shared ->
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
  [%expect {| (reused 0) |}]
;;

let%expect_test "packed rotary gradients cover every token, channel and bias tile" =
  let show ~batch ~heads ~depth =
    let time = 2048 in
    let builder = Openxla.Builder.create "pack_rotary_gradients" in
    let input index element_type dims =
      X.parameter builder ~index (Shape.create_iarray element_type dims)
    in
    let packed index = input index BF16 [: batch; time; 3; heads; depth :] in
    let table index = input index F32 [: time; depth / 2 :] in
    let scale = X.scalar_f32 builder #8192.s in
    let { Fp8_layout.by_token; by_channel; bias_sums } =
      packed_gradient
        (packed 0)
        ~cos:(table 1)
        ~sin:(table 2)
        ~eps:0x1p-23
        ~query_scale:1.25
        ~dy:(packed 3)
        ~scale
    in
    let dims op = Shape.dims_iarray (X.shape op) in
    print_s
      [%message
        "Rotary"
          ~by_token:(dims by_token : int iarray)
          ~by_channel:(dims by_channel : int iarray)
          ~bias_sums:(dims bias_sums : int iarray)]
  in
  show ~batch:4 ~heads:4 ~depth:64;
  [%expect
    {| (Rotary (by_token (8192 768)) (by_channel (768 8192)) (bias_sums (256 768))) |}];
  show ~batch:4 ~heads:4 ~depth:128;
  [%expect
    {|
    (Rotary (by_token (8192 1536)) (by_channel (1536 8192))
     (bias_sums (256 1536)))
    |}];
  show ~batch:8 ~heads:4 ~depth:64;
  [%expect
    {|
    (Rotary (by_token (16384 768)) (by_channel (768 16384))
     (bias_sums (512 768)))
    |}];
  show ~batch:8 ~heads:4 ~depth:128;
  [%expect
    {|
    (Rotary (by_token (16384 1536)) (by_channel (1536 16384))
     (bias_sums (512 1536)))
    |}];
  show ~batch:8 ~heads:6 ~depth:128;
  [%expect
    {|
    (Rotary (by_token (16384 2304)) (by_channel (2304 16384))
     (bias_sums (512 2304)))
    |}]
;;
