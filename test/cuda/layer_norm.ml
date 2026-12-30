open! Core
open! Fox_core

let%fox normalize
  ~(kind : (Operators_intf.Layer_norm.kind[@static]))
  ~(fused : (bool[@static]))
  ~(residual : (bool[@static]))
  ~(weight : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape prefix @ [ width ]]))
  : (Value.t[@shape prefix @ [ width ]])
  =
  let eps = 1e-4 in
  let y =
    match kind, fused with
    | Layer, false ->
      Value.cast
        ((Fox_nn.layer_norm ~eps () [@fox]) ~weight (Value.cast x Float32))
        Bfloat16
    | Layer, true -> (Fox_nn.fused_layer_norm ~eps () [@fox]) ~weight x
    | Rms, false ->
      Value.cast
        ((Fox_nn.rms_norm ~eps () [@fox]) ~weight (Value.cast x Float32))
        Bfloat16
    | Rms, true -> (Fox_nn.fused_rms_norm ~eps () [@fox]) ~weight x
  in
  match residual with
  | false -> y
  | true -> Value.add (Value.cast x Bfloat16) y
;;

let compare_result name ~expected ~actual =
  let widen x =
    eval ~f:(fun () -> Value.cast x Float32) |> Value.to_typed_tensor_exn Float32
  in
  let expected = widen expected in
  let actual = widen actual in
  let dims = Tensor.Typed.dims expected in
  if not ([%equal: int iarray] dims (Tensor.Typed.dims actual))
  then
    raise_s [%message "Unexpected layer norm shape" (name : string) (dims : int iarray)];
  Tensor.Typed.iteri expected ~f:(fun index expected ->
    let actual = Tensor.Typed.get actual index in
    if not Float32.(abs (actual - expected) <= 1e-4s + (1e-5s * abs expected))
    then
      raise_s
        [%message
          "CUDA layer norm mismatch"
            (name : string)
            (dims : int iarray)
            (index : int iarray)
            (expected : Float32.t)
            (actual : Float32.t)])
;;

let check client ~kind ~width ~rows ~residual ~bf16 =
  let init dims f =
    Tensor.init Float32 ~dims ~f:(fun i -> Float32.of_float (f i)) |> Value.of_tensor
  in
  let dims = [: 1; rows; width :] in
  let x =
    init dims (fun i ->
      let col = i.:(2) in
      match i.:(1) % 3 with
      | 0 -> Float.of_int (col % 8) -. 3.5
      | 1 -> 1024. +. if col % 2 = 0 then 0.015625 else -0.015625
      | _ -> 5.)
  in
  let weight = init [: width :] (fun i -> Float.of_int ((i.:(0) % 5) - 2) /. 2.) in
  let direction = init dims (fun i -> Float.of_int (((i.:(1) + i.:(2)) % 7) - 3) /. 4.) in
  let narrow value =
    match bf16 with
    | false -> value
    | true -> eval ~f:(fun () -> Value.cast value Bfloat16)
  in
  let x = narrow x
  and direction = narrow direction in
  let cotangents = eval ~f:(fun () -> Value.cast direction Bfloat16) in
  let run ~fused =
    let f = normalize ~kind ~fused ~residual in
    let ~value, ~cotangent:(~weight:dw, dx) =
      match fused, bf16 with
      | false, true ->
        (* Check the explicit rounding of the input gradient before its residual addition.
           XLA can fuse away this intermediate Bfloat16 cast. *)
        eval ~f:(fun () -> (Fox.vjp f [@fox]) ~weight x ~cotangents)
      | _ -> Fox.jit ~client ~result:`Host (Fox.vjp f) ~weight x ~cotangents
    in
    let ~value:_, ~tangent =
      match fused, bf16 with
      | false, true ->
        eval ~f:(fun () -> (Fox.jvp f [@fox]) ~weight x ~tangents:(~weight, direction))
      | _ ->
        Fox.jit ~client ~result:`Host (Fox.jvp f) ~weight x ~tangents:(~weight, direction)
    in
    ~value, ~dw, ~dx, ~tangent
  in
  let ~value, ~dw, ~dx, ~tangent = run ~fused:true in
  let ~value:y, ~dw:w, ~dx:x, ~tangent:t = run ~fused:false in
  compare_result "primal" ~expected:y ~actual:value;
  compare_result "gain gradient" ~expected:w ~actual:dw;
  compare_result "input gradient" ~expected:x ~actual:dx;
  compare_result "tangent" ~expected:t ~actual:tangent
;;

let run client =
  (* Include a single row, masked columns, both nanoGPT widths and residual accumulation.
     The full batch uses the same per-program tiling. *)
  List.iter [ Operators_intf.Layer_norm.Layer; Rms ] ~f:(fun kind ->
    List.iter [ false; true ] ~f:(fun bf16 ->
      let check = check ~kind ~bf16 in
      check client ~width:8 ~rows:1 ~residual:false;
      check client ~width:24 ~rows:3 ~residual:true;
      check client ~width:128 ~rows:24 ~residual:true;
      check client ~width:384 ~rows:8 ~residual:true;
      check client ~width:768 ~rows:16 ~residual:false;
      check client ~width:768 ~rows:8 ~residual:true;
      check client ~width:1024 ~rows:4 ~residual:true;
      check client ~width:1024 ~rows:8 ~residual:true))
;;
