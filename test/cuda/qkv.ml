open! Core
open! Ox
open! Fox_core

let%fox reference
  ~(eps : (float[@static]))
  ~(query_scale : (float[@static]))
  (table : (Fox_nn.Rotary.t[@static]))
  (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  : (Value.t[@shape [ batch; time; 3; heads; depth ]])
  =
  let dims = Value.dims qkv in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let heads = dims.:(3) in
  let depth = dims.:(4) in
  let weight =
    Tensor.Typed.create Float32 ~dims:[: depth :] 1.s |> Value.of_typed_tensor
  in
  let normalize part =
    Value.slice qkv ~dim:2 ~start:part ~stop:(part + 1)
    |> Value.reshape ~dims:[: batch; time; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    |> fun x ->
    (Fox_nn.rms_norm ~eps () [@fox]) ~weight (Value.cast x Float32)
    |> (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) table
  in
  let pack x =
    Value.cast x Bfloat16
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    |> Value.reshape ~dims:[: batch; time; 1; heads; depth :]
  in
  let query = Value.scale (normalize 0) query_scale |> pack in
  let key = normalize 1 |> pack in
  let value = Value.slice qkv ~dim:2 ~start:2 ~stop:3 in
  Value.concat [ query; key; value ] ~dim:2
;;

let compare_result name ~expected ~actual =
  if not (Shape.equal (Value.shape expected) (Value.shape actual))
  then
    raise_s
      [%message
        "Unexpected packed QKV result"
          (name : string)
          ~expected:(Value.shape expected : Shape.t)
          ~actual:(Value.shape actual : Shape.t)];
  let expected = Value.to_typed_tensor_exn Bfloat16 expected in
  let actual = Value.to_typed_tensor_exn Bfloat16 actual in
  Tensor.Typed.iteri expected ~f:(fun index expected ->
    let actual = Tensor.Typed.get actual index in
    (* Account for the different Float32 reduction tree, with an absolute tolerance near
       zero. V must pass through bit for bit in both derivatives. *)
    let equivalent =
      match index.:(2) with
      | 2 -> Bfloat16.to_bits expected = Bfloat16.to_bits actual
      | _ ->
        let x = Bfloat16.to_float expected in
        let y = Bfloat16.to_float actual in
        Float.(abs (x - y) <= 1e-5 + (0x1p-7 * abs x))
    in
    if not equivalent
    then
      raise_s
        [%message
          "CUDA rotary QKV mismatch"
            (name : string)
            (index : int iarray)
            (expected : Bfloat16.t)
            (actual : Bfloat16.t)])
;;

let check client ~time ~heads ~depth =
  let eps = 0x1p-23 in
  let query_scale = 0.12 *. Float.sqrt (Float.of_int depth) in
  let table =
    let freqs =
      Iarray.init (depth / 2) ~f:(fun i ->
        if i < depth / 4 then Float32.of_float (-1. /. Float.of_int (i + 1)) else 0.s)
    in
    Fox_nn.Rotary.of_frequencies ~time ~offset:2 freqs
  in
  let dims = [: 2; time; 3; heads; depth :] in
  let init f =
    Tensor.init Bfloat16 ~dims ~f:(fun i -> Bfloat16.of_float (f i)) |> Value.of_tensor
  in
  let x =
    init (fun i ->
      if i.:(0) = 0 && i.:(1) = 0
      then 0.
      else Float.sin (Float.of_int ((17 * i.:(1)) + (5 * i.:(2)) + i.:(3) + i.:(4))))
  in
  let direction =
    init (fun i ->
      Float.of_int ((((3 * i.:(0)) + i.:(2) + (7 * i.:(3)) + i.:(4)) % 13) - 6) /. 8.)
  in
  let run layer =
    let ~value, ~cotangent =
      Fox.jit ~client ~result:`Host (Fox.vjp layer) x ~cotangents:direction
    in
    let ~value:_, ~tangent =
      Fox.jit ~client ~result:`Host (Fox.jvp layer) x ~tangents:direction
    in
    ~value, ~cotangent, ~tangent
  in
  let ~value, ~cotangent, ~tangent = run (reference ~eps ~query_scale table) in
  let ~value:y, ~cotangent:dx, ~tangent:dy =
    run (Fox_nn.Rotary.fused_qkv ~eps ~query_scale table)
  in
  compare_result "forward" ~expected:value ~actual:y;
  compare_result "reverse" ~expected:cotangent ~actual:dx;
  compare_result "tangent" ~expected:tangent ~actual:dy
;;

(* The combined pullback may overwrite the cuDNN gradient. In the separate calls that
   gradient is supplied by the caller, so it cannot be reused. *)
let check_attention_pullback client =
  let batch = 2 in
  let time = 64 in
  let heads = 6 in
  let depth = 128 in
  let table = Fox_nn.Rotary.create ~time ~depth () in
  let prepare = Fox_nn.Rotary.fused_qkv ~eps:0x1p-23 ~query_scale:1.25 table in
  let%fox attend (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
    : (Value.t[@shape [ batch; time; heads; depth ]])
    =
    (Fox_nn.fused_causal_attention ~dropout:0. [@fox]) qkv
  in
  let%fox together (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
    : (Value.t[@shape [ batch; time; heads; depth ]])
    =
    (attend [@fox]) ((prepare [@fox]) qkv)
  in
  let sample dims =
    Tensor.init Bfloat16 ~dims ~f:(fun i ->
      let v = Iarray.fold i ~init:3 ~f:(fun a b -> ((a * 11) + b) % 17) in
      Bfloat16.of_float (Float.of_int (v - 8) /. 16.))
    |> Value.of_tensor
  in
  let input = sample [: batch; time; 3; heads; depth :] in
  let cotangents = sample [: batch; time; heads; depth :] in
  let packed = Fox.jit ~client ~result:`Host prepare input in
  let ~value:_, ~cotangent:gradient =
    Fox.jit ~client ~result:`Host (Fox.vjp attend) packed ~cotangents
  in
  let ~value:_, ~cotangent:expected =
    Fox.jit ~client ~result:`Host (Fox.vjp prepare) input ~cotangents:gradient
  in
  let ~value:_, ~cotangent:actual =
    Fox.jit ~client ~result:`Host (Fox.vjp together) input ~cotangents
  in
  compare_result "attention pullback" ~expected ~actual
;;

let run client =
  check client ~time:1 ~heads:1 ~depth:8;
  check client ~time:3 ~heads:3 ~depth:32;
  check client ~time:13 ~heads:6 ~depth:128;
  check client ~time:3 ~heads:4 ~depth:256;
  check_attention_pullback client
;;
