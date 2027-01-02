open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op

type encoding =
  | Doubled
  | Packed

type rotation =
  { direct : string
  ; transposed : string
  ; saved : string
  }

type kernels =
  { eden : string
  ; four_six : string
  ; encoding : encoding
  ; rotation : rotation option
  }

let render_eden ~blocks ~load ~conversion =
  Quartet_source.eden
  |> String.substr_replace_all ~pattern:"$LOAD" ~with_:load
  |> String.substr_replace_all ~pattern:"$E2M1" ~with_:conversion
  |> String.substr_replace_all ~pattern:"$BLOCKS" ~with_:(Int.to_string blocks)
;;

let render_rotation ~inputs ~source =
  let load =
    Quartet_source.eden_rotate
    |> String.substr_replace_all ~pattern:"$INPUTS" ~with_:inputs
    |> String.substr_replace_all ~pattern:"$SOURCE" ~with_:source
  in
  render_eden ~blocks:512 ~load ~conversion:Quartet_source.eden_sm103
;;

let rotate_bf16 ~row_stride ~col_stride =
  let source =
    Quartet_source.eden_bf16
    |> String.substr_replace_all ~pattern:"$ROW_STRIDE" ~with_:row_stride
    |> String.substr_replace_all ~pattern:"$COL_STRIDE" ~with_:col_stride
  in
  let inputs = "      %source: !tt.ptr<bf16> {tt.divisibility = 16 : i32}," in
  render_rotation ~inputs ~source
;;

let kernels ~eden ~four_six ~encoding ~rotation =
  let ~load, ~store =
    match encoding with
    | Doubled ->
      ~load:Quartet_source.four_six_load, ~store:Quartet_source.four_six_doubled
    | Packed ->
      ~load:Quartet_source.four_six_paired, ~store:Quartet_source.four_six_packed
  in
  { eden = render_eden ~blocks:128 ~load:Quartet_source.eden_load ~conversion:eden
  ; four_six =
      Quartet_source.four_six
      |> String.substr_replace_all ~pattern:"$LOAD" ~with_:load
      |> String.substr_replace_all ~pattern:"$E2M1" ~with_:four_six
      |> String.substr_replace_all ~pattern:"$STORE" ~with_:store
  ; encoding
  ; rotation
  }
;;

let portable =
  let round block =
    String.substr_replace_all Quartet_source.round_e2m1 ~pattern:"$BLOCK" ~with_:block
  in
  kernels
    ~encoding:Doubled
    ~eden:(round "!tile" ^ "\n" ^ Quartet_source.pack_e2m1)
    ~four_six:(round "!candidates")
    ~rotation:None
;;

let sm103 =
  let direct = rotate_bf16 ~row_stride:"%row_major" ~col_stride:"%unit_stride" in
  let transposed = rotate_bf16 ~row_stride:"%unit_stride" ~col_stride:"%col_major" in
  let saved =
    let inputs =
      {|      %codes_base: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %scale_base: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %global_base: !tt.ptr<f32>,|}
    in
    render_rotation ~inputs ~source:Quartet_source.eden_saved
  in
  kernels
    ~encoding:Packed
    ~eden:Quartet_source.eden_sm103
    ~four_six:Quartet_source.four_six_sm103
    ~rotation:(Some { direct; transposed; saved })
;;

(* Use the tested capability explicitly. PJRT reports [None] if the devices disagree or
   their compute capability is unavailable. Those clients keep the portable kernels. *)
let select (capability : Openxla.Client.Cuda_capability.t option) =
  match capability with
  | Some { major = 10; minor = 3 } -> sm103
  | Some _ | None -> portable
;;

(* See IST-DASLab/CloverLM at 806f175, quartet2/python/quartet2/linear.py. Keep these
   three components separate so the CUDA backend can pass the two packed matrices and
   their block scales to a native scaled dot. *)
module Quantized = struct
  type t =
    { values : X.t
    ; scales : X.t
    ; scale : X.t
    }
end

let dims x = Openxla.Shape.dims_iarray (X.shape x)
let transpose x = X.transpose_iarray x [: 1; 0 :]
let scalar b x = X.scalar_f32 b (F32.unbox (Float32.of_float x))
let word b x = X.scalar_s32 b (I32.unbox (Int32.of_int_exn x))

let nonzero x =
  X.select ~mask:(X.eq x (X.zeros_like x)) ~on_true:(X.ones_like x) ~on_false:x
;;

let blocks x =
  let shape = dims x in
  X.reshape_iarray x [: shape.:(0); shape.:(1) / 16; 16 :]
;;

let spread ~like x = X.broadcast_in_dim_iarray x ~dims:(dims like) ~axes:[: 0; 1 :]
let maximum x = X.reduce_max_iarray (X.abs x) ~axes:[: 2 :]
let inner ~lhs ~rhs = X.reduce_sum_iarray (X.mul lhs rhs) ~axes:[: 2 :]

let four_over_six_xla b input : Quantized.t =
  let x = blocks (X.convert input F32) in
  let peak = maximum x in
  let global_peak = X.reduce_max_iarray peak ~axes:[: 0; 1 :] in
  let scale = nonzero (X.mul global_peak (scalar b (1. /. (6. *. 256.)))) in
  let candidate limit =
    let scales = X.div (X.mul peak (scalar b (1. /. limit))) scale |> X.round_f8e4m3fn in
    let divisor = X.mul (nonzero scales) scale in
    let values = X.div x (spread ~like:x divisor) |> X.round_f4e2m1fn in
    let diff = X.sub x (X.mul values (spread ~like:x (X.mul scales scale))) in
    ~values, ~scales, ~error:(inner ~lhs:diff ~rhs:diff)
  in
  let six = candidate 6. in
  let four = candidate 4. in
  let ~values:v6, ~scales:s6, ~error:e6 = six in
  let ~values:v4, ~scales:s4, ~error:e4 = four in
  let use_four = X.lt e4 e6 in
  let selected = X.select ~mask:(spread ~like:x use_four) ~on_true:v4 ~on_false:v6 in
  { values = X.reshape_iarray selected (dims input)
  ; scales = X.select ~mask:use_four ~on_true:s4 ~on_false:s6
  ; scale
  }
;;

let four_over_six_cuda b input ~elements ~kernels : Quantized.t =
  let shape = dims input in
  let peak = X.reduce_max_iarray (X.abs (X.convert input F32)) ~axes:[: 0; 1 :] in
  let scale = nonzero (X.mul peak (scalar b (1. /. (6. *. 256.)))) in
  let scales = [: shape.:(0); shape.:(1) / 16 :] in
  let values =
    match kernels.encoding with
    | Doubled -> Openxla.Shape.create_iarray S8 shape
    | Packed -> Openxla.Shape.create_iarray U8 [: shape.:(0); shape.:(1) / 2 :]
  in
  let outputs =
    X.unsafe_triton_call
      ~name:"four_six"
      ~ir:kernels.four_six
      ~grid:(~x:(elements / 2048), ~y:1, ~z:1)
      ~num_warps:4
      ~num_stages:1
      ~results:[: values; Openxla.Shape.create_iarray BF16 scales :]
      [: input; scale :]
  in
  match outputs with
  | [: codes; scales :] ->
    let values =
      match kernels.encoding with
      | Doubled -> X.mul (X.convert codes F32) (scalar b 0.5)
      | Packed -> codes
    in
    { values; scales = X.convert scales F32; scale }
  | _ -> assert false
;;

let four_over_six b ~kernels input =
  let elements = Openxla.Shape.num_elements (X.shape input) in
  match kernels with
  | Some kernels when elements <= Int32.to_int_exn Int32.max_value ->
    four_over_six_cuda b input ~elements ~kernels
  | Some _ | None -> four_over_six_xla b input
;;

let unscaled (q : Quantized.t) =
  let x = blocks q.values in
  X.mul x (spread ~like:x q.scales) |> fun x -> X.reshape_iarray x (dims q.values)
;;

let packed_values (q : Quantized.t) =
  match Openxla.Shape.element_type (X.shape q.values) with
  | U8 -> true
  | _ -> false
;;

(* A packed operand that the backwards pass needs can be decoded two columns at a time.
   Keep the Float32 block and tensor multiplications separate. *)
let e2m1_pairs =
  let open Stdlib.Bigarray in
  let levels = [: 0.; 0.5; 1.; 1.5; 2.; 3.; 4.; 6. :] in
  Array2.init float32 c_layout 256 2 (fun byte column ->
    let code = byte lsr (4 * column) in
    let value = levels.:(code land 7) in
    if code land 8 = 0 then value else -.value)
  |> genarray_of_array2
;;

let unpack b (q : Quantized.t) =
  if packed_values q
  then (
    let shape = dims q.values in
    let rows = shape.:(0) in
    let bytes = shape.:(1) in
    let indices = X.reshape_iarray (X.convert q.values S32) [: rows * bytes :] in
    let pairs = X.index_select (X.constant b e2m1_pairs) ~axis:0 ~indices in
    { q with values = X.reshape_iarray pairs [: rows; 2 * bytes :] })
  else q
;;

let dequantize b (q : Quantized.t) =
  X.convert (X.mul (unscaled (unpack b q)) q.scale) BF16
;;

let dot ~cuda ~packed ~(lhs : Quantized.t) ~(rhs : Quantized.t) =
  let scale = X.mul lhs.scale rhs.scale in
  let result =
    if cuda
    then (
      let product = if packed then X.packed_nvfp4_dot else X.nvfp4_dot in
      product
        ~lhs:lhs.values
        ~rhs:rhs.values
        ~lhs_scales:lhs.scales
        ~rhs_scales:rhs.scales
        ~scale)
    else
      X.mul (X.matmul ~precision:`Highest (unscaled lhs) (transpose (unscaled rhs))) scale
  in
  X.convert result BF16
;;

(* H_128 is symmetric. Both sides of one dot use the same random signs on the contracting
   axis. The rotation is refreshed for each projection key. *)
let hadamard =
  let open Stdlib.Bigarray in
  let h = Array2.create float32 c_layout 128 128 in
  let c = 1. /. Float.sqrt 128. in
  for i = 0 to 127 do
    for j = 0 to 127 do
      h.{i, j} <- (if Int.popcount (i land j) % 2 = 0 then c else -.c)
    done
  done;
  genarray_of_array2 h
;;

let rotation b ~bits =
  let h = X.constant b hadamard in
  let negative = X.lt (bits ~stream:0 ~dims:[: 128 :]) (X.scalar_s64 b #0L) in
  let signs = X.broadcast_in_dim_iarray negative ~dims:(dims h) ~axes:[: 0 :] in
  X.convert (X.select ~mask:signs ~on_true:(X.neg h) ~on_false:h) BF16
;;

let rotate ~matrix x =
  let shape = dims x in
  let rows = shape.:(0) * (shape.:(1) / 128) in
  let grouped = X.reshape_iarray x [: rows; 128 :] in
  X.reshape_iarray (X.matmul_f32 grouped matrix) shape
;;

(* For normal E4M3 values, the next 20 bits of the Float32 significand give the
   probability of rounding up. The reference uses 16 bits of noise. Subnormals use
   round-to-nearest. *)
let stochastic_scale b ~noise x =
  let bits = X.bitcast x S32 in
  let tail = X.bit_and bits (word b 0xfffff) in
  let threshold = X.bit_and (X.convert noise S32) (word b 0xffff0) in
  let rounded =
    X.select
      ~mask:(X.gt tail threshold)
      ~on_true:(X.bit_or bits (word b 0xfffff))
      ~on_false:(X.bit_and bits (word b (lnot 0xfffff)))
  in
  X.select ~mask:(X.lt x (scalar b 0.015625)) ~on_true:x ~on_false:(X.bitcast rounded F32)
;;

let eden_blocks b rotated =
  let x = blocks rotated in
  let base = X.mul (maximum x) (scalar b (17. /. 16. *. 0.93 /. 6.)) in
  (* Truncate to four fraction bits before rounding the values. The EDEN correction then
     preserves the inner product with the unrounded block. *)
  let base = X.bitcast (X.bit_and (X.bitcast base S32) (word b (lnot 0x7ffff))) F32 in
  let norm = X.div x (spread ~like:x (nonzero base)) in
  let values = X.round_f4e2m1fn norm in
  let xx = inner ~lhs:norm ~rhs:norm in
  let xy = inner ~lhs:norm ~rhs:values in
  let corrected =
    X.select
      ~mask:(X.eq xy (X.zeros_like xy))
      ~on_true:base
      ~on_false:(X.mul base (X.div xx (nonzero xy)))
  in
  (* XLA can eliminate a Float32 -> Bfloat16 -> Float32 conversion on CUDA. The rounded
     block scales determine both the global maximum and the E4M3 draws. *)
  let rounded = X.optimization_barrier (X.convert corrected BF16) in
  let corrected = X.convert rounded F32 in
  ~values:(X.reshape_iarray values (dims rotated)), ~corrected
;;

let eden_cuda ~name ~ir ~grid ~shape operands =
  let scales = [: shape.:(0); shape.:(1) / 16 :] in
  let outputs =
    X.unsafe_triton_call
      ~name
      ~ir
      ~grid
      ~num_warps:4
      ~num_stages:1
      ~results:
        [: Openxla.Shape.create_iarray U8 [: shape.:(0); shape.:(1) / 2 :]
         ; Openxla.Shape.create_iarray BF16 scales
        :]
      operands
  in
  match outputs with
  | [: values; corrected :] -> ~values, ~corrected:(X.convert corrected F32)
  | _ -> assert false
;;

(* E is contiguous. Group 64 adjacent rows of width 128 to avoid strided loads and stores.
   A transpose needs the original leading dimension. The two-dimensional CUDA grid limits
   its second axis to 65535 programs. *)
let rotation_grid ~contiguous shape =
  let x = shape.:(1) / 128 in
  let y = shape.:(0) / 64 in
  if contiguous && x * y <= 65_535
  then Some (~x:1, ~y:(x * y), ~z:1)
  else if y <= 65_535
  then Some (~x, ~y, ~z:1)
  else None
;;

type operand =
  | Direct of X.t
  | Transposed of X.t
  | Saved of Quantized.t

let eden b ~kernels ~matrix ~noise operand : Quantized.t =
  let shape =
    match operand with
    | Direct x -> dims x
    | Transposed x ->
      let d = dims x in
      [: d.:(1); d.:(0) :]
    | Saved q ->
      let d = dims q.scales in
      [: d.:(1) * 16; d.:(0) :]
  in
  let contiguous =
    match operand with
    | Direct _ -> true
    | Transposed _ | Saved _ -> false
  in
  let grid = rotation_grid ~contiguous shape in
  let ~values, ~corrected =
    match Option.bind kernels ~f:(fun k -> k.rotation), grid with
    | Some rotation, Some grid ->
      let ~ir, ~inputs =
        match operand with
        | Direct x -> ~ir:rotation.direct, ~inputs:[: x; matrix :]
        | Transposed x -> ~ir:rotation.transposed, ~inputs:[: x; matrix :]
        | Saved q ->
          ( ~ir:rotation.saved
          , ~inputs:[: q.values; X.convert q.scales BF16; q.scale; matrix :] )
      in
      eden_cuda ~name:"rotate_eden" ~ir ~grid ~shape inputs
    | _ ->
      let input =
        match operand with
        | Direct x -> x
        | Transposed x -> transpose x
        | Saved q -> dequantize b q |> transpose
      in
      let rotated = rotate ~matrix input in
      (match kernels with
       | Some kernels ->
         let elements = Openxla.Shape.num_elements (X.shape rotated) in
         eden_cuda
           ~name:"eden"
           ~ir:kernels.eden
           ~grid:(~x:(elements / 2048), ~y:1, ~z:1)
           ~shape
           [: rotated :]
       | None -> eden_blocks b rotated)
  in
  let scale =
    X.mul (X.reduce_max_iarray corrected ~axes:[: 0; 1 :]) (scalar b (1. /. 256.))
  in
  let scales =
    stochastic_scale
      b
      ~noise:(noise ~dims:(dims corrected))
      (X.div corrected (nonzero scale))
  in
  (* The CUDA scaled dot rounds each adjusted scale to E4M3. The portable implementation
     also serves the CPU dot and needs explicit rounding. *)
  let scales =
    match kernels with
    | Some _ -> scales
    | None -> X.round_f8e4m3fn scales
  in
  { values; scales; scale }
;;

let lower b ~kernels ~random_bits ~key ~weight ~pass input =
  let cuda = Option.is_some kernels in
  let four_over_six = four_over_six b ~kernels in
  match (pass : X.t Operators_intf.Quartet.pass) with
  | Forward ->
    let lhs = four_over_six input in
    let rhs = four_over_six weight in
    (* An operand beyond the signed indexing limit uses the XLA fallback. *)
    if packed_values lhs && packed_values rhs
    then dot ~cuda ~packed:true ~lhs ~rhs
    else dot ~cuda ~packed:false ~lhs:(unpack b lhs) ~rhs:(unpack b rhs)
  | Tangent _ ->
    invalid_arg "Fox.quartet_linear: use vjp or grad for the stochastic pullback"
  | Backward { cotangent; wrt } ->
    let seeds = random_bits ~key ~dims:[: 5 :] in
    let bits ~stream ~dims =
      let seed = X.slice_iarray seeds ~starts:[: stream :] ~limits:[: stream + 1 :] in
      random_bits ~key:(X.reshape_iarray seed [::]) ~dims
    in
    let matrix = rotation b ~bits in
    (* Both operands of the scaled product must use the same representation. *)
    let fits x =
      Openxla.Shape.num_elements (X.shape x) <= Int32.to_int_exn Int32.max_value
    in
    let other =
      match wrt with
      | `Input -> weight
      | `Weight -> input
    in
    let kernels = Option.filter kernels ~f:(fun _ -> fits cotangent && fits other) in
    let packed = Option.is_some kernels in
    let quantize stream = eden b ~kernels ~matrix ~noise:(bits ~stream) in
    (match wrt with
     | `Input ->
       dot
         ~cuda
         ~packed
         ~lhs:(quantize 1 (Direct cotangent))
         ~rhs:(quantize 2 (Saved (four_over_six weight)))
     | `Weight ->
       dot
         ~cuda
         ~packed
         ~lhs:(quantize 3 (Transposed cotangent))
         ~rhs:(quantize 4 (Saved (four_over_six input))))
;;

let%expect_test "both Quartet conversions require a common SM 10.3 target" =
  let show capability =
    let { eden; four_six; encoding; rotation } = select capability in
    let conversion ir =
      let has substring = String.is_substring ir ~substring in
      if List.exists
           [ "$E2M1"
           ; "$BLOCK"
           ; "$STORE"
           ; "$LOAD"
           ; "$INPUTS"
           ; "$SOURCE"
           ; "$ROW_STRIDE"
           ; "$COL_STRIDE"
           ]
           ~f:has
      then "unexpanded"
      else if has "cvt.rn.satfinite.e2m1x2.f32"
      then "hardware"
      else "portable"
    in
    let rotation =
      Option.map rotation ~f:(fun { direct; transposed; saved } ->
        [%message
          ""
            ~direct:(conversion direct : string)
            ~transposed:(conversion transposed : string)
            ~saved:(conversion saved : string)])
    in
    let packed =
      match encoding with
      | Packed -> true
      | Doubled -> false
    in
    print_s
      [%message
        (packed : bool)
          (capability : Openxla.Client.Cuda_capability.t option)
          ~eden:(conversion eden : string)
          ~four_six:(conversion four_six : string)
          (rotation : Sexp.t option)]
  in
  show None;
  [%expect
    {|
    ((packed false) (capability ()) (eden portable) (four_six portable)
     (rotation ()))
    |}];
  show (Some { major = 8; minor = 9 });
  [%expect
    {|
    ((packed false) (capability (((major 8) (minor 9)))) (eden portable)
     (four_six portable) (rotation ()))
    |}];
  show (Some { major = 10; minor = 0 });
  [%expect
    {|
    ((packed false) (capability (((major 10) (minor 0)))) (eden portable)
     (four_six portable) (rotation ()))
    |}];
  show (Some { major = 10; minor = 3 });
  [%expect
    {|
    ((packed true) (capability (((major 10) (minor 3)))) (eden hardware)
     (four_six hardware)
     (rotation (((direct hardware) (transposed hardware) (saved hardware)))))
    |}];
  show (Some { major = 12; minor = 0 });
  [%expect
    {|
    ((packed false) (capability (((major 12) (minor 0)))) (eden portable)
     (four_six portable) (rotation ()))
    |}]
;;

let%expect_test "rotation groups contiguous tiles and respects the CUDA Y limit" =
  let show ~contiguous shape =
    match rotation_grid ~contiguous shape with
    | None -> print_endline "split"
    | Some (~x, ~y, ~z) -> print_s [%message (x : int) (y : int) (z : int)]
  in
  show ~contiguous:true [: 32_768; 3_584 :];
  [%expect {| ((x 1) (y 14336) (z 1)) |}];
  show ~contiguous:false [: 3_584; 32_768 :];
  [%expect {| ((x 256) (y 56) (z 1)) |}];
  show ~contiguous:true [: 32_768; 16_384 :];
  [%expect {| ((x 128) (y 512) (z 1)) |}];
  show ~contiguous:false [: 4_194_176; 128 :];
  [%expect {| ((x 1) (y 65534) (z 1)) |}];
  show ~contiguous:false [: 4_194_304; 128 :];
  [%expect {| split |}]
;;
