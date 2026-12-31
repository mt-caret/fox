open! Core
open! Ox_kernel
open Openxla

type t =
  { by_token : Op.t
  ; by_channel : Op.t
  ; bias_sums : Op.t
  }

let supports_squared_relu ~tokens ~channels =
  match tokens, channels with
  | (8192 | 16384), 2048 | 16384, 3072 -> true
  | _ -> false
;;

(* The kernel writes two contiguous matrices of E4M3FN codes. Decoding exposes F8E4M3FN
   operands to the cuBLASLt rewrite without re-rounding either matrix. *)
let layouts ~tokens ~channels ~tile_rows ~run =
  let results =
    [: Shape.create_iarray U8 [: tokens; channels :]
     ; Shape.create_iarray U8 [: channels; tokens :]
     ; Shape.create_iarray F32 [: tokens / tile_rows; channels :]
    :]
  in
  match run ~results with
  | [: rows; columns; bias_sums :] ->
    { by_token = Op.decode_f8e4m3fn rows
    ; by_channel = Op.decode_f8e4m3fn columns
    ; bias_sums
    }
  | _ -> assert false
;;

let check_scale scale =
  let shape = Op.shape scale in
  match Shape.element_type shape, Shape.dims_iarray shape with
  | F32, [::] -> ()
  | _ -> invalid_arg "Fox: FP8 packing requires a Float32 scalar scale"
;;

(* The contraction's fixed input scale is 2. The BF16 neighbors of sqrt(448 / 2) are
   14.9375 and 15. Their squares round to 223 and 225. The cutoff is identical with or
   without a BF16 round after squaring. *)
let first_saturated = 15.

(* The matcher and the dot must agree on the two divisors. *)
let incoming_scale = 0x1p24
let weight_scale = 0x1p9

(* The same conversion and pair of stores serve the ordinary pullback, the contraction
   inputs, and the pullback that computes its input tile directly. *)
let program ~name ~rows ~cols mode =
  let open Squared_relu_source in
  let wide = Poly.equal mode `Wide_operand in
  let load_tile bounded =
    ( ~types:""
    , ~inputs:{|      %gradient: !tt.ptr<$SCALAR> {tt.divisibility = 16 : i32},|}
    , ~load:{|    %g = tt.addptr %gradient, %start : !tt.ptr<$SCALAR>, i64
    %gb = tt.splat %g : !tt.ptr<$SCALAR> -> !source_ptrs
    %gp = tt.addptr %gb, %index : !source_ptrs, !indices
    $DESTINATION = tt.load %gp : !source_ptrs|}
    , ~bounded )
  in
  let ~types, ~inputs, ~load, ~bounded =
    match mode with
    | `Operand | `Wide_operand -> load_tile None
    | `Pullback bounded -> load_tile (Some bounded)
    | `Contraction ->
      ( ~types:contraction_types
      , ~inputs:{|      %codes: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %weights: !tt.ptr<i8> {tt.divisibility = 16 : i32},|}
      , ~load:contraction
      , ~bounded:(Some true) )
  in
  let ~args, ~bias, ~transform, ~sums =
    match bounded with
    | None ->
      ( ~args:inputs
      , ~bias:""
      , ~transform:(if wide
                    then ""
                    else "    %x = arith.extf %input : !bf16_tile to !tile")
      , ~sums:"" )
    | Some bounded ->
      let transform =
        pullback
        |> String.substr_replace_all ~pattern:"$BOUNDED" ~with_:(Bool.to_string bounded)
        |> String.substr_replace_all
             ~pattern:"$FIRST_SATURATED"
             ~with_:(sprintf "%.1f" first_saturated)
      in
      ( ~args:(inputs ^ {|
      %pre: !tt.ptr<bf16> {tt.divisibility = 16 : i32},|})
      , ~bias:{|,
      %sums: !tt.ptr<f32> {tt.divisibility = 16 : i32}|}
      , ~transform
      , ~sums:partial_sums )
  in
  List.fold
    [ "$PROGRAM", name
    ; "$ROWS", Int.to_string rows
    ; "$COLS", Int.to_string cols
    ; "$DOT_TYPES", types
    ; "$INPUTS", args
    ; "$BIAS_PARAMETER", bias
    ; "$LOAD", load
    ; ("$SCALAR", if wide then "f32" else "bf16")
    ; ("$DESTINATION", if wide then "%x" else "%input")
    ; "$RESCALE", sprintf "%.17g" (1. /. (incoming_scale *. weight_scale))
    ; "$TRANSFORM", transform
    ; "$PARTIAL_SUMS", sums
    ]
    ~init:template
    ~f:(fun ir (pattern, with_) -> String.substr_replace_all ir ~pattern ~with_)
;;

let squared_relu ~bounded ~pre ~cotangent ~scale =
  (* Validate the actual operands before generating pointer arithmetic. The kernel writes
     unmasked 128 by 32 tiles in both orientations. *)
  let shape = Op.shape pre in
  let ~tokens, ~channels =
    match Shape.element_type shape, Shape.dims_iarray shape with
    | BF16, [: tokens; channels :] when supports_squared_relu ~tokens ~channels ->
      ~tokens, ~channels
    | _ -> invalid_arg "Fox: unsupported squared ReLU gradient matrix"
  in
  let incoming = Op.shape cotangent in
  (match Shape.element_type incoming, Shape.dims_iarray incoming with
   | BF16, [: rows; cols :] when rows = tokens && cols = channels -> ()
   | _ -> invalid_arg "Fox: expected a matching Bfloat16 cotangent");
  check_scale scale;
  let name = "squared_relu_vjp" in
  let ir = program ~name ~rows:tokens ~cols:channels (`Pullback bounded) in
  layouts ~tokens ~channels ~tile_rows:128 ~run:(fun ~results ->
    Op.unsafe_triton_call
      ~name
      ~ir
      ~grid:(~x:(channels / 32), ~y:(tokens / 128), ~z:1)
      ~num_warps:4
      ~num_stages:1
      ~results
      [: cotangent; pre; scale :])
;;

module Contraction = struct
  type operand =
    | Incoming
    | Weight

  let factor = function
    | Incoming -> incoming_scale
    | Weight -> weight_scale
  ;;

  let matrix_size ~kind ~rows ~cols op =
    let shape = Op.shape op in
    match Shape.element_type shape, Shape.dims_iarray shape with
    | actual, [: r; c :] when Poly.equal actual kind && r = rows && c = cols -> ()
    | _ -> invalid_arg "Fox: unexpected FP8 contraction operand"
  ;;

  (* The original weight is [width; channels]. The contraction gradient consumes its
     transposed codes directly. The weight gradient instead needs the transposed dY. In
     each case the native product already transposes its second operand in cuBLAS. *)
  let pack role ~matrix ~scale ~inverse =
    let ~name, ~rows, ~cols =
      match role with
      | Incoming -> ~name:"pack_dy", ~rows:16384, ~cols:768
      | Weight -> ~name:"pack_weight", ~rows:768, ~cols:3072
    in
    let kind = Shape.element_type (Op.shape matrix) in
    let mode =
      match kind with
      | BF16 -> `Operand
      | F32 -> `Wide_operand
      | _ -> invalid_arg "Fox: FP8 packing requires a Bfloat16 or Float32 matrix"
    in
    matrix_size ~kind ~rows ~cols matrix;
    let ir = program ~name ~rows ~cols mode in
    check_scale scale;
    check_scale inverse;
    let outputs =
      Op.unsafe_triton_call
        ~name
        ~ir
        ~grid:(~x:(cols / 32), ~y:(rows / 128), ~z:1)
        ~num_warps:4
        ~num_stages:1
        ~results:
          [: Shape.create_iarray U8 [: rows; cols :]
           ; Shape.create_iarray U8 [: cols; rows :]
          :]
        [: matrix; scale :]
    in
    match outputs with
    | [: by_row; by_column :] ->
      let ~dot, ~native =
        match role with
        | Incoming -> ~dot:by_row, ~native:by_column
        | Weight -> ~dot:by_column, ~native:by_row
      in
      let decoded = Op.convert (Op.mul (Op.decode_f8e4m3fn native) inverse) BF16 in
      ~dot, ~remaining:(Op.transpose_iarray decoded [: 1; 0 :])
    | _ -> assert false
  ;;

  let fused ~incoming ~weight ~pre ~scale =
    let tokens = 16384
    and channels = 3072 in
    matrix_size ~kind:U8 ~rows:tokens ~cols:768 incoming;
    matrix_size ~kind:U8 ~rows:channels ~cols:768 weight;
    matrix_size ~kind:BF16 ~rows:tokens ~cols:channels pre;
    check_scale scale;
    let name = "contraction_vjp" in
    let ir = program ~name ~rows:tokens ~cols:channels `Contraction in
    layouts ~tokens ~channels ~tile_rows:128 ~run:(fun ~results ->
      Op.unsafe_triton_call
        ~name
        ~ir
        ~grid:(~x:(channels / 32), ~y:(tokens / 128), ~z:1)
        ~num_warps:4
        ~num_stages:3
        ~results
        [: incoming; weight; pre; scale :])
  ;;
end

let%expect_test "both orientations retain the matrix extents and the bias reduces token \
                 tiles"
  =
  let show ~bounded ~tokens ~channels =
    let builder = Builder.create "pack_gradients" in
    let input index =
      Op.parameter builder ~index (Shape.create_iarray BF16 [: tokens; channels :])
    in
    let scale = Op.scalar_f32 builder #8192.s in
    let { by_token; by_channel; bias_sums } =
      squared_relu ~bounded ~pre:(input 0) ~cotangent:(input 1) ~scale
    in
    let shape op = Op.shape op |> Shape.dims_iarray in
    let token_dims = shape by_token in
    let channel_dims = shape by_channel in
    let bias_dims = shape bias_sums in
    let hlo =
      Computation.tuple_iarray [: by_token; by_channel; bias_sums :]
      |> Computation.to_hlo_text
    in
    let decodes =
      List.count
        (String.split_lines hlo)
        ~f:(String.is_substring ~substring:"bitcast-convert(")
    in
    print_s
      [%message
        "Packed"
          ~by_token:(token_dims : int iarray)
          ~by_channel:(channel_dims : int iarray)
          ~bias_sums:(bias_dims : int iarray)
          (decodes : int)]
  in
  show ~bounded:false ~tokens:8192 ~channels:2048;
  [%expect
    {|
    (Packed (by_token (8192 2048)) (by_channel (2048 8192)) (bias_sums (64 2048))
     (decodes 2))
    |}];
  show ~bounded:true ~tokens:16384 ~channels:3072;
  [%expect
    {|
    (Packed (by_token (16384 3072)) (by_channel (3072 16384))
     (bias_sums (128 3072)) (decodes 2))
    |}]
;;

let%expect_test "the contraction cutoff agrees for every BF16 input" =
  let module B = Fox_core.Bfloat16 in
  let matches x =
    let square = if Float.(x > 0.) then x *. x else 0. in
    let expected y = Float.(y *. 2. > 448.) in
    let actual = Float.(x >= first_saturated) in
    Bool.equal actual (expected square)
    && Bool.equal actual (expected (B.to_float (B.of_float square)))
  in
  let patterns = 1 lsl 16 in
  let disagreements =
    Sequence.range 0 patterns
    |> Sequence.count ~f:(fun bits -> not (matches (B.to_float (B.of_bits_exn bits))))
  in
  print_s [%message (patterns : int) (disagreements : int)];
  [%expect {| ((patterns 65536) (disagreements 0)) |}]
;;
