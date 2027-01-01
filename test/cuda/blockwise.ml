open! Core
open! Fox_core
module B = Fox_nn.Block_fp8

let run client =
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
