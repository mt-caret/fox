open! Core
open! Fox_core
module B = Fox_nn.Block_fp8

let check_rounded client =
  (* Exact thresholds and their two neighbours across the usable F32 exponent range. Keep
     one partial group and one nonfinite value in each row. *)
  let rows = 3 * 246 in
  let x =
    Tensor.init Float32 ~dims:[: rows; 35 :] ~f:(fun i ->
      let row = i.:(0) in
      match i.:(1) with
      | 0 ->
        let delta = Float.of_int ((row % 3) - 1) *. 0x1p-15 in
        Float32.of_float (Float.ldexp (448. +. delta) ((row / 3) - 126))
      | 1 -> Float32.nan
      | 32 -> Float32.infinity
      | 33 -> Float32.of_float 0x1.fffffep127
      | 34 -> Float32.of_float (-0x1.fp127)
      | _ -> 0.s)
    |> Value.of_tensor
  in
  let q = B.quantize ~format:Mxfp8 ~operand:Activation in
  let ~values, ~scales = Fox.jit ~client ~result:`Host q x in
  let ~values:expected, ~scales:reference = eval ~f:(fun () -> (q [@fox]) x) in
  let values = Value.to_tensor_exn values in
  if not (Tensor.allclose ~equal_nan:true values (Value.to_tensor_exn expected))
  then failwith "MX E4M3 values differ from eager";
  let scales = Value.to_tensor_exn scales in
  let reference = Value.to_tensor_exn reference in
  for row = 0 to rows - 1 do
    for column = 0 to 1 do
      let at t = Tensor.get_exn Float32 t [: row; column :] |> Float32.to_float in
      let actual = at scales in
      let expected = at reference in
      if not (Float.equal actual expected)
      then
        raise_s
          [%message
            "MX scale changed"
              (row : int)
              (column : int)
              (actual : float)
              (expected : float)]
    done
  done
;;

let check_projection client format =
  let matrix ~rows ~columns ~offset =
    Tensor.init Float32 ~dims:[: rows; columns :] ~f:(fun i ->
      let row = i.:(0) in
      let column = i.:(1) in
      let hash = (row * 13) + (column * 11) + offset in
      let value =
        if row % 32 = 0 || column % 32 = 0
        then Float.ldexp 448. ((hash % 3) - 4)
        else Float.of_int (hash % 31) *. 0.25
      in
      Float32.of_float value)
    |> Value.of_tensor
  in
  (* Force distinct reduction lengths and partial tiles in all three directions. *)
  let x = matrix ~rows:37 ~columns:65 ~offset:2 in
  let weight = matrix ~rows:65 ~columns:129 ~offset:5 in
  let cotangents = matrix ~rows:37 ~columns:129 ~offset:13 in
  let pull = Fox.vjp (B.linear ~format) in
  let run = Fox.jit ~client ~result:`Host pull in
  let ~value, ~cotangent:(~bias:_, ~weight:dw, dx) = run ~weight x ~cotangents in
  let ~value:y, ~cotangent:(~bias:_, ~weight:w, input) =
    eval ~f:(fun () -> (pull [@fox]) ~weight x ~cotangents)
  in
  let check name ~actual ~expected =
    if not (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual))
    then
      raise_s
        [%message "Block FP8 projection changed" (name : string) (format : B.format)]
  in
  check "forward" ~actual:value ~expected:y;
  check "input" ~actual:dx ~expected:input;
  check "weight" ~actual:dw ~expected:w
;;

let run client =
  check_rounded client;
  check_projection client Blockwise;
  check_projection client Mxfp8
;;
