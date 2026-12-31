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
  let ir =
    Squared_relu_source.program
    |> String.substr_replace_all ~pattern:"$BOUNDED" ~with_:(Bool.to_string bounded)
    |> String.substr_replace_all
         ~pattern:"$FIRST_SATURATED"
         ~with_:(sprintf "%.1f" first_saturated)
    |> String.substr_replace_all ~pattern:"$ROWS" ~with_:(Int.to_string tokens)
    |> String.substr_replace_all ~pattern:"$COLS" ~with_:(Int.to_string channels)
  in
  layouts ~tokens ~channels ~tile_rows:128 ~run:(fun ~results ->
    Op.unsafe_triton_call
      ~name:"squared_relu_vjp"
      ~ir
      ~grid:(~x:(channels / 32), ~y:(tokens / 128), ~z:1)
      ~num_warps:4
      ~num_stages:1
      ~results
      [: cotangent; pre; scale :])
;;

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
