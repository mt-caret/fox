open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core
module B = Fox_nn.Block_fp8

let matrix ~rows ~columns f =
  Tensor.init Float32 ~dims:[: rows; columns :] ~f:(fun i ->
    Float32.of_float (f ~row:i.:(0) ~column:i.:(1)))
  |> Value.of_tensor
;;

let at x ~row ~column =
  Tensor.get_exn Float32 (Value.to_tensor_exn x) [: row; column :] |> Float32.to_float
;;

let%expect_test "a weight outlier changes its whole tile, an activation only its row" =
  let x =
    matrix ~rows:129 ~columns:129 (fun ~row ~column ->
      match row, column with
      | 0, 0 -> 448. *. 1024.
      | 1, 1 -> 1.
      | 0, 128 -> -3.5
      | 128, 0 -> 7.
      | _ -> 0.)
  in
  let run operand =
    let format = B.Blockwise in
    let ~values, ~scales = Fox.jit ~result:`Host (B.quantize ~format ~operand) x in
    let y = Fox.jit ~result:`Host (B.dequantize ~format ~operand) ~values ~scales in
    let small = at y ~row:1 ~column:1 in
    let outlier = at y ~row:0 ~column:0 in
    print_s [%message (small : float) (outlier : float)];
    scales
  in
  let weights = run Weight in
  print_s [%sexp (weights : Value.t)];
  [%expect
    {|
    ((small   0)
     (outlier 458752))
    (Tensor
      ((1024     0.0078125)
       (0.015625 1))
      (dims (2 2))
      (type_ Float32))
    |}];
  let activations = run Activation in
  print_s [%sexp (Value.dims activations : int iarray)];
  [%expect {|
    ((small   1)
     (outlier 458752))
    (129 2)
    |}]
;;

let%expect_test "MX scales straddle exact E4M3 thresholds and round half to even" =
  let x =
    matrix ~rows:1 ~columns:34 (fun ~row:_ ~column ->
      match column with
      | 0 -> 448.
      | 1 -> 1.0625
      | 2 -> 1.1875
      | 32 -> 448. +. 0x1p-15
      | _ -> 0.)
  in
  let ~values, ~scales =
    Fox.jit ~result:`Host (B.quantize ~format:Mxfp8 ~operand:Activation) x
  in
  let at column = at values ~row:0 ~column in
  let rounded = List.map [ 0; 1; 2; 32 ] ~f:at in
  print_s [%message (scales : Value.t) (rounded : float list)];
  [%expect
    {|
    ((scales (Tensor ((1 2)) (dims (1 2)) (type_ Float32)))
     (rounded (448 1 1.25 224)))
    |}]
;;

let%expect_test "MX scale stays exact at every normal power-of-two transition" =
  let rows = 3 * 246 in
  let x =
    matrix ~rows ~columns:1 (fun ~row ~column:_ ->
      let delta = Float.of_int ((row % 3) - 1) *. 0x1p-15 in
      Float.ldexp (448. +. delta) ((row / 3) - 126))
  in
  let run scales =
    let count =
      List.count (List.init rows ~f:Fn.id) ~f:(fun row ->
        let exponent = (row / 3) - 126 + if row % 3 = 2 then 1 else 0 in
        Float.equal (at scales ~row ~column:0) (Float.ldexp 1. exponent))
    in
    print_s [%message (count : int) (rows : int)]
  in
  let q = B.quantize ~format:Mxfp8 ~operand:Weight in
  let ~values:_, ~scales = eval ~f:(fun () -> (q [@fox]) x) in
  run scales;
  [%expect {|
    ((count 738)
     (rows  738))
    |}];
  let ~values:_, ~scales = Fox.jit ~result:`Host q x in
  run scales;
  [%expect {|
    ((count 738)
     (rows  738))
    |}]
;;

let%expect_test "MX reconstruction stays finite at the last E4M3 rounding boundary" =
  let inputs peak =
    [ peak
    ; -.peak
    ; 248. *. 0x1p120
    ; -248. *. 0x1p120
    ; 224. *. 0x1p120
    ; Float.infinity
    ; Float.neg_infinity
    ; Float.nan
    ; -0.
    ]
  in
  let rows peak = [ inputs peak; List.map (inputs peak) ~f:(fun x -> x *. 0.5) ] in
  let f32 =
    rows 0x1.fffffep127
    |> List.map ~f:(List.map ~f:Float32.of_float)
    |> Tensor.of_list2_exn Float32
    |> Value.of_tensor
  in
  let bf16 =
    rows 0x1.fep127
    |> List.map ~f:(List.map ~f:Bfloat16.of_float)
    |> Tensor.of_list2_exn Bfloat16
    |> Value.of_tensor
  in
  let quantize = B.quantize ~format:Mxfp8 ~operand:Activation in
  let dequantize = B.dequantize ~format:Mxfp8 ~operand:Activation in
  let run ~quantize ~dequantize x =
    let ~values, ~scales = quantize x in
    let output = dequantize ~values ~scales in
    let codes = List.init 8 ~f:(fun column -> at values ~row:0 ~column) in
    let decoded = List.init 5 ~f:(fun column -> at output ~row:0 ~column /. 0x1p120) in
    let smaller = at values ~row:1 ~column:0 in
    let negative_zero =
      Float.equal (1. /. at output ~row:0 ~column:8) Float.neg_infinity
    in
    print_s
      [%message
        (codes : float list)
          (decoded : float list)
          (smaller : float)
          (negative_zero : bool)]
  in
  eval ~f:(fun () -> run ~quantize:(quantize [@fox]) ~dequantize:(dequantize [@fox]) f32);
  [%expect
    {|
    ((codes (240 -240 240 -240 224 448 -448 NAN))
     (decoded (240 -240 240 -240 224))
     (smaller       256)
     (negative_zero true))
    |}];
  let jit =
    run
      ~quantize:(Fox.jit ~result:`Host quantize)
      ~dequantize:(Fox.jit ~result:`Host dequantize)
  in
  jit f32;
  [%expect
    {|
    ((codes (240 -240 240 -240 224 448 -448 NAN))
     (decoded (240 -240 240 -240 224))
     (smaller       256)
     (negative_zero true))
    |}];
  jit bf16;
  [%expect
    {|
    ((codes (240 -240 240 -240 224 448 -448 NAN))
     (decoded (240 -240 240 -240 224))
     (smaller       256)
     (negative_zero true))
    |}]
;;

let%expect_test "zero and nonfinite values never make a scale zero, infinite or NaN" =
  let nonfinite = [ Float.infinity; Float.neg_infinity; Float.nan ] in
  let x =
    [ [ 0.; 0.; 0.; 0. ]; nonfinite @ [ 3.5 ]; nonfinite @ [ 0. ] ]
    |> List.map ~f:(List.map ~f:Float32.of_float)
    |> Tensor.of_list2_exn Float32
    |> Value.of_tensor
  in
  let show format =
    let ~values, ~scales =
      Fox.jit ~result:`Host (B.quantize ~format ~operand:Activation) x
    in
    print_s [%message (values : Value.t) (scales : Value.t)]
  in
  show Blockwise;
  [%expect
    {|
    ((values (
       Tensor
       ((0   0    0   0)
        (448 -448 NAN 448)
        (448 -448 NAN 0))
       (dims (3 4))
       (type_ Float32)))
     (scales (
       Tensor
       ((1)
        (0.0078125)
        (1))
       (dims (3 1))
       (type_ Float32))))
    |}];
  show Mxfp8;
  [%expect
    {|
    ((values (
       Tensor
       ((0   0    0   0)
        (448 -448 NAN 448)
        (448 -448 NAN 0))
       (dims (3 4))
       (type_ Float32)))
     (scales (
       Tensor
       ((1)
        (0.0078125)
        (1))
       (dims (3 1))
       (type_ Float32))))
    |}]
;;

let%expect_test "reconstruction validates the whole scale grid" =
  let values = matrix ~rows:2 ~columns:33 (fun ~row:_ ~column:_ -> 1.) in
  let ~values, ~scales =
    eval ~f:(fun () -> (B.quantize ~format:Blockwise ~operand:Weight [@fox]) values)
  in
  require_does_raise (fun () ->
    eval ~f:(fun () ->
      (B.dequantize ~format:Mxfp8 ~operand:Weight [@fox]) ~values ~scales));
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function dequantize"
     ("Fox shape mismatch"
       (path scales)
       (axis 0)
       (dim (Var rows))
       (expected 2)
       (actual   1)))
    |}]
;;

let%expect_test "zero-size axes retain their logical extents" =
  let show ~rows ~columns =
    let x = matrix ~rows ~columns (fun ~row:_ ~column:_ -> 0.) in
    let ~values, ~scales =
      Fox.jit ~result:`Host (B.quantize ~format:Blockwise ~operand:Weight) x
    in
    let values = Value.dims values in
    let scales = Value.dims scales in
    print_s [%message (values : int iarray) (scales : int iarray)]
  in
  show ~rows:0 ~columns:129;
  [%expect {|
    ((values (0 129))
     (scales (0 2)))
    |}];
  show ~rows:4 ~columns:0;
  [%expect {|
    ((values (4 0))
     (scales (1 0)))
    |}]
;;

(* Independent scalar oracle. Search the 127 positive finite codes and break ties by the
   low bit. Compute tile scales from coordinates, without padding or reshaping. *)
module Oracle = struct
  type matrix = float array array

  let matrix ~rows ~columns ~f : matrix =
    Array.init rows ~f:(fun row -> Array.init columns ~f:(fun column -> f ~row ~column))
  ;;

  let rows (a : matrix) = Array.length a
  let columns (a : matrix) = Array.length a.(0)

  let transpose a =
    matrix ~rows:(columns a) ~columns:(rows a) ~f:(fun ~row ~column -> a.(column).(row))
  ;;

  let fp32 x = Float32.to_float (Float32.of_float x)

  let codes =
    Array.init 127 ~f:(fun bits ->
      let exponent = bits lsr 3 in
      let fraction = bits land 7 in
      if exponent = 0
      then Float.ldexp (Float.of_int fraction) (-9)
      else Float.ldexp (Float.of_int (8 + fraction)) (exponent - 10))
  ;;

  let nearest x =
    let magnitude = Float.abs x in
    let index =
      match
        Array.binary_search
          codes
          ~compare:Float.compare
          `First_greater_than_or_equal_to
          magnitude
      with
      | None -> 126
      | Some 0 -> 0
      | Some high ->
        let midpoint = (codes.(high) +. codes.(high - 1)) *. 0.5 in
        (match Float.compare magnitude midpoint with
         | 0 -> if high land 1 = 0 then high else high - 1
         | n -> if n > 0 then high else high - 1)
    in
    Float.copysign codes.(index) x
  ;;

  let round ~format ~operand a =
    let size =
      match (format : B.format) with
      | Blockwise -> 128
      | Mxfp8 -> 32
    in
    let height =
      match format, (operand : B.operand) with
      | Blockwise, Weight -> 128
      | Blockwise, Activation | Mxfp8, (Activation | Weight) -> 1
    in
    let maxima =
      Array.make_matrix
        ~dimx:((rows a + height - 1) / height)
        ~dimy:((columns a + size - 1) / size)
        0.
    in
    Array.iteri a ~f:(fun i row ->
      Array.iteri row ~f:(fun j x ->
        let block = maxima.(i / height) in
        block.(j / size) <- Float.max block.(j / size) (Float.abs x)));
    matrix ~rows:(rows a) ~columns:(columns a) ~f:(fun ~row ~column ->
      let peak = maxima.(row / height).(column / size) in
      let scale =
        if Float.equal peak 0.
        then 1.
        else (
          match format with
          | Blockwise -> fp32 (peak /. 448.)
          | Mxfp8 ->
            let fraction, exponent = Float.frexp (peak /. 448.) in
            Float.ldexp 1. (if Float.equal fraction 0.5 then exponent - 1 else exponent))
      in
      fp32 (nearest (fp32 (a.(row).(column) /. scale)) *. scale))
  ;;

  let product ~left ~right =
    matrix ~rows:(rows left) ~columns:(rows right) ~f:(fun ~row ~column ->
      Array.fold2_exn left.(row) right.(column) ~init:0. ~f:(fun acc a b ->
        acc +. (a *. b)))
  ;;

  let to_value a =
    Tensor.init
      Float32
      ~dims:[: rows a; columns a :]
      ~f:(fun i -> Float32.of_float a.(i.:(0)).(i.:(1)))
    |> Value.of_tensor
  ;;

  let agrees expected value =
    Array.for_alli expected ~f:(fun row elements ->
      Array.for_alli elements ~f:(fun column y ->
        let error = Float.abs (at value ~row ~column -. y) in
        Float.(error <= 1e-4 * (1. + abs y))))
  ;;
end

let%expect_test "all three products use the current reduction axis" =
  let module O = Oracle in
  let run format ~rows ~inputs ~outputs =
    let sample ~rows ~columns ~offset =
      O.matrix ~rows ~columns ~f:(fun ~row ~column ->
        (* Checkerboard signs keep each dot product away from cancellation while
           exercising both signs in each operand. *)
        let magnitude = 1 + (((row * 31) + (column * 19) + offset) % 20) in
        let value = if (row + column + offset) % 2 = 0 then magnitude else -magnitude in
        (* MX scales differ by powers of two. Use occasional outliers so some neighbours
           underflow only along one of the two axes. *)
        let exponent =
          if (row + column + offset) % 71 <> 0
          then -3
          else (
            match format with
            | B.Blockwise -> 3
            | Mxfp8 -> 14)
        in
        Float.ldexp (Float.of_int value) exponent)
    in
    let x = sample ~rows ~columns:inputs ~offset:3 in
    let w = sample ~rows:inputs ~columns:outputs ~offset:17 in
    let dy = sample ~rows ~columns:outputs ~offset:5 in
    let act = O.round ~format ~operand:Activation in
    let weight = O.round ~format ~operand:Weight in
    let forward = O.product ~left:(act x) ~right:(weight (O.transpose w)) in
    let dx = O.product ~left:(act dy) ~right:(weight w) in
    let dw = O.product ~left:(act (O.transpose x)) ~right:(act (O.transpose dy)) in
    let vjp = Fox.vjp (B.linear ~format) in
    let pull = Fox.jit ~result:`Host vjp in
    let ~value, ~cotangent:(~bias:_, ~weight:actual_dw, actual_dx) =
      pull ~weight:(O.to_value w) (O.to_value x) ~cotangents:(O.to_value dy)
    in
    (* Blockwise weights use square tiles and are invariant under transpose. Neither
       row-scaled activations nor MX-scaled weights have that property. *)
    let reused_dx =
      O.product ~left:(act dy) ~right:(O.transpose (weight (O.transpose w)))
    in
    let reused_dw = O.product ~left:(O.transpose (act x)) ~right:(O.transpose (act dy)) in
    print_s
      [%message
        (format : B.format)
          ~forward:(O.agrees forward value : bool)
          ~input:(O.agrees dx actual_dx : bool)
          ~weight:(O.agrees dw actual_dw : bool)
          ~transposed_weight:(O.agrees reused_dx actual_dx : bool)
          ~transposed_activations:(O.agrees reused_dw actual_dw : bool)]
  in
  run Blockwise ~rows:131 ~inputs:9 ~outputs:7;
  [%expect
    {|
    ((format                 Blockwise)
     (forward                true)
     (input                  true)
     (weight                 true)
     (transposed_weight      true)
     (transposed_activations false))
    |}];
  run Mxfp8 ~rows:41 ~inputs:67 ~outputs:35;
  [%expect
    {|
    ((format                 Mxfp8)
     (forward                true)
     (input                  true)
     (weight                 true)
     (transposed_weight      false)
     (transposed_activations false))
    |}]
;;

let%expect_test "BF16 output and prefix, unquantized bias cotangent with remat" =
  let tensor dims f =
    Tensor.init Bfloat16 ~dims ~f:(fun i -> Bfloat16.of_float (f i)) |> Value.of_tensor
  in
  let x = tensor [: 2; 2; 3 :] (fun _ -> 1.) in
  let weight = tensor [: 3; 2 :] (fun _ -> 1.) in
  let bias = tensor [: 2 :] (fun i -> if i.:(0) = 0 then 1. else -1.) in
  let cotangents =
    tensor [: 2; 2; 2 :] (fun i -> if i.:(2) = 0 then 0.30078125 else 1.)
  in
  let run format =
    let vjp = Fox.vjp (Fox.remat (B.linear ~format)) in
    let pull = Fox.jit ~result:`Host vjp in
    let ~value, ~cotangent:(~bias, ~weight:dw, dx) = pull ~bias ~weight x ~cotangents in
    let at value indices =
      Tensor.get_exn Bfloat16 (Value.to_tensor_exn value) indices |> Bfloat16.to_float
    in
    let db = Option.value_exn bias in
    let input = at dx [: 0; 0; 0 :] in
    let weight = at dw [: 0; 0 :] in
    print_s [%message (value : Value.t) (db : Value.t) (input : float) (weight : float)]
  in
  run Blockwise;
  [%expect
    {|
    ((value (
       Tensor
       (((4 2) (4 2))
        ((4 2) (4 2)))
       (dims (2 2 2))
       (type_ Bfloat16)))
     (db (Tensor (1.203125 4) (dims (2)) (type_ Bfloat16)))
     (input  1.2890625)
     (weight 1.203125))
    |}];
  run Mxfp8;
  [%expect
    {|
    ((value (
       Tensor
       (((4 2) (4 2))
        ((4 2) (4 2)))
       (dims (2 2 2))
       (type_ Bfloat16)))
     (db (Tensor (1.203125 4) (dims (2)) (type_ Bfloat16)))
     (input  1.3125)
     (weight 1.25))
    |}]
;;

let%expect_test "input, weight and bias precision must agree" =
  let x = matrix ~rows:2 ~columns:3 (fun ~row:_ ~column:_ -> 1.) in
  let weight =
    Tensor.init Bfloat16 ~dims:[: 3; 4 :] ~f:(fun _ -> Bfloat16.of_float 1.)
    |> Value.of_tensor
  in
  require_does_raise (fun () ->
    eval ~f:(fun () -> (B.linear ~format:Mxfp8 [@fox]) ~weight x));
  [%expect
    {|
    (Invalid_argument
     "Block_fp8.linear: expected matching Float32 or Bfloat16 operands")
    |}];
  let bias = Tensor.of_list Bfloat16 [ Bfloat16.of_float 1. ] |> Value.of_tensor in
  let weight = matrix ~rows:3 ~columns:1 (fun ~row:_ ~column:_ -> 1.) in
  require_does_raise (fun () ->
    eval ~f:(fun () -> (B.linear ~format:Mxfp8 [@fox]) ~weight ~bias x));
  [%expect {| (Invalid_argument "Block_fp8.linear: bias must have the input type") |}]
;;

let%expect_test "two projections retain BF16 inputs and replay the hidden activation" =
  let ones dims =
    Tensor.init Bfloat16 ~dims ~f:(fun _ -> Bfloat16.of_float 1.) |> Value.of_tensor
  in
  let x = ones [: 1; 2 :] in
  let weight = ones [: 2; 2 :] in
  let%fox block ~(weight : (Value.t[@shape [ 2; 2 ]])) ~(x : (Value.t[@shape [ 1; 2 ]]))
    : (Value.t[@shape [ 1; 2 ]])
    =
    let linear = B.linear ~format:Mxfp8 [@fox] in
    linear ~weight (linear ~weight x)
  in
  let run ~checkpoint =
    let f = if checkpoint then Fox.remat block else block in
    let params = Fox.Spec.treeable (Fox.Fn.input f) in
    let value, pull =
      eval ~f:(fun () ->
        vjp params (module Value) ~f:(Fox.Fn.call f) ~primals:(~weight, ~x))
    in
    let expr =
      build_expr
        (module Value)
        params
        ~in_tree_def:(Value_tree.Def.leaf_of_shape (Value.shape value))
        ~f:pull
    in
    let saved =
      Map.data expr.consts
      |> List.filter ~f:(fun x -> not (Iarray.is_empty (Value.dims x)))
      |> List.map ~f:(fun x -> Value.type_ x, Value.dims x)
      |> List.sort ~compare:[%compare: Type.Packed.t * int iarray]
    in
    let ~weight:dw, ~x:dx = eval ~f:(fun () -> pull x) in
    print_s
      [%message (saved : (Type.Packed.t * int iarray) list) (dw : Value.t) (dx : Value.t)]
  in
  run ~checkpoint:false;
  [%expect
    {|
    ((saved (
       (Bfloat16 (1 2))
       (Bfloat16 (1 2))
       (Bfloat16 (2 2))))
     (dw (
       Tensor
       ((4 4)
        (4 4))
       (dims (2 2))
       (type_ Bfloat16)))
     (dx (Tensor ((4 4)) (dims (1 2)) (type_ Bfloat16))))
    |}];
  run ~checkpoint:true;
  [%expect
    {|
    ((saved (
       (Bfloat16 (1 2))
       (Bfloat16 (2 2))))
     (dw (
       Tensor
       ((4 4)
        (4 4))
       (dims (2 2))
       (type_ Bfloat16)))
     (dx (Tensor ((4 4)) (dims (1 2)) (type_ Bfloat16))))
    |}]
;;
