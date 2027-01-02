open! Core
open! Ox
open! Fox_core

let%fox matmul_f32 (a : (Value.t[@shape [ m; k ]])) (b : (Value.t[@shape [ k; n ]]))
  : (Value.t[@shape [ m; n ]])
  =
  Value.matmul a b
;;

let%fox matmul_bf16 (a : (Value.t[@shape [ m; k ]])) (b : (Value.t[@shape [ k; n ]]))
  : (Value.t[@shape [ m; n ]])
  =
  Value.matmul (Value.cast a Bfloat16) (Value.cast b Bfloat16)
  |> fun y -> Value.cast y Float32
;;

let%fox attn_loss
  (q : (Value.t[@shape [ batch; heads; time; depth ]]))
  (k : (Value.t[@shape [ batch; heads; time; depth ]]))
  (v : (Value.t[@shape [ batch; heads; time; depth ]]))
  : (Value.t[@shape []])
  =
  let y =
    (Fox_nn.scaled_dot_product_attention ~causal:true () [@fox]) ~query:q ~key:k ~value:v
  in
  let y = (Fox_nn.layer_norm () [@fox]) y |> (Fox_nn.gelu ~approximate:true () [@fox]) in
  Value.mean (Value.mul y y)
;;

let%fox dropout_mask (key : (Value.t[@shape []])) : (Value.t[@shape [ 2; 8; 16 ]]) =
  (Fox_random.dropout_mask_from_key ~rate:0.1 ~dims:[: 2; 8; 16 :] [@fox]) key
;;

let%fox donated_step (state : (Value.t[@shape [ n ]])) (delta : (Value.t[@shape [ n ]]))
  : next:(Value.t[@shape [ n ]]) * total:(Value.t[@shape []])
  =
  let next = Value.add state delta in
  ~next, ~total:(Value.sum next)
;;

let check ~label ?(tol = 1e-4) ~expected actual =
  let actual = Value.to_tensor_exn actual in
  let expected = Value.to_tensor_exn expected in
  let actual_f = Tensor.to_typed_exn Float32 actual in
  let expected_f = Tensor.to_typed_exn Float32 expected in
  let max_diff = ref 0. in
  Tensor.Typed.iteri expected_f ~f:(fun idx e ->
    let a = Tensor.Typed.get actual_f idx in
    let d = Float.abs (Float32.to_float a -. Float32.to_float e) in
    if Float.(d > !max_diff) then max_diff := d);
  if Float.(!max_diff > tol) || not (Float.is_finite !max_diff)
  then
    raise_s
      [%message
        "Metal mismatch"
          (label : string)
          (max_diff : float ref)
          (actual : Tensor.t)
          (expected : Tensor.t)]
;;

let check_exact ~label ~expected actual =
  let actual = Value.to_tensor_exn actual in
  let expected = Value.to_tensor_exn expected in
  if not (Tensor.allclose actual expected)
  then
    raise_s
      [%message
        "Metal exact mismatch" (label : string) (actual : Tensor.t) (expected : Tensor.t)]
;;

let run_test label f =
  f ();
  printf "%s: OK\n%!" label
;;

let () =
  let client = Openxla.Client.metal () in
  let platform = Openxla.Client.platform_name client in
  let device_kind = Openxla.Client.device_kind client in
  let device_count = Openxla.Client.device_count client in
  let local_device_count = Openxla.Client.local_device_count client in
  let bytes_in_use = Openxla.Client.bytes_in_use client in
  print_s
    [%message
      "Metal client"
        (platform : string)
        (device_kind : string)
        (device_count : int)
        (local_device_count : int)
        (bytes_in_use : int64 option)];
  let a =
    Tensor.init Float32 ~dims:[: 32; 64 :] ~f:(fun i ->
      Float32.of_float (Float.of_int ((((i.:(0) * 64) + i.:(1)) % 17) - 8) *. 0.1))
    |> Value.of_tensor
  in
  let b =
    Tensor.init Float32 ~dims:[: 64; 32 :] ~f:(fun i ->
      Float32.of_float (Float.of_int ((((i.:(0) * 32) + i.:(1)) % 13) - 6) *. 0.1))
    |> Value.of_tensor
  in
  run_test "matmul_f32" (fun () ->
    let expected = eval ~f:(fun () -> (matmul_f32 [@fox]) a b) in
    let f = Fox.jit ~client ~result:`Host matmul_f32 in
    let actual = f a b in
    check ~label:"matmul_f32" ~expected actual);
  run_test "matmul_bf16" (fun () ->
    let expected = eval ~f:(fun () -> (matmul_bf16 [@fox]) a b) in
    let f = Fox.jit ~client ~result:`Host matmul_bf16 in
    let actual = f a b in
    check ~label:"matmul_bf16" ~tol:1e-2 ~expected actual);
  run_test "attn_grad_and_value" (fun () ->
    let mk seed =
      Fox_random.normal
        ~type_:Float32
        ~std:0.5
        ~dims:[: 2; 4; 16; 32 :]
        (Fox_random.key seed)
    in
    let q = mk 1 in
    let k = mk 2 in
    let v = mk 3 in
    let%fox grad_attn
      (q : (Value.t[@shape [ batch; heads; time; depth ]]))
      (k : (Value.t[@shape [ batch; heads; time; depth ]]))
      (v : (Value.t[@shape [ batch; heads; time; depth ]]))
      : value:(Value.t[@shape []])
        * dq:(Value.t[@shape [ batch; heads; time; depth ]])
        * dk:(Value.t[@shape [ batch; heads; time; depth ]])
        * dv:(Value.t[@shape [ batch; heads; time; depth ]])
      =
      let%fox f
        ((q, k, v) :
          (Value.t[@shape [ batch; heads; time; depth ]])
          * (Value.t[@shape [ batch; heads; time; depth ]])
          * (Value.t[@shape [ batch; heads; time; depth ]]))
        : (Value.t[@shape []])
        =
        (attn_loss [@fox]) q k v
      in
      let ~value, ~gradient:(dq, dk, dv) = (Fox.grad_and_value f [@fox]) (q, k, v) in
      ~value, ~dq, ~dk, ~dv
    in
    let ~value:ev, ~dq:edq, ~dk:edk, ~dv:edv =
      eval ~f:(fun () -> (grad_attn [@fox]) q k v)
    in
    let compiled = Fox.jit ~client ~result:`Host grad_attn in
    let ~value, ~dq, ~dk, ~dv = compiled q k v in
    check ~label:"value" ~tol:1e-3 ~expected:ev value;
    check ~label:"dq" ~tol:1e-3 ~expected:edq dq;
    check ~label:"dk" ~tol:1e-3 ~expected:edk dk;
    check ~label:"dv" ~tol:1e-3 ~expected:edv dv);
  run_test "dropout_mask_splitmix64" (fun () ->
    let key = Fox_random.key 42 |> Fox_random.device_key in
    let expected = eval ~f:(fun () -> (dropout_mask [@fox]) key) in
    let compiled = Fox.jit ~client ~result:`Host dropout_mask in
    let actual = compiled key in
    check_exact ~label:"dropout_mask" ~expected actual);
  run_test "donation_and_async" (fun () ->
    let init = Tensor.of_list Float32 [ 1.0s; 2.0s; 3.0s; 4.0s ] |> Value.of_tensor in
    let delta = Tensor.of_list Float32 [ 0.5s; 0.5s; 0.5s; 0.5s ] |> Value.of_tensor in
    let step =
      Fox.jit ~client ~dispatch:`Async ~donate:(fun (s, _) -> [ s ]) donated_step
    in
    let state = Fox_jit.device_put ~client init in
    let ~next:s1, ~total:t1 = step state delta in
    let ~next:s2, ~total:t2 = step s1 delta in
    Fox_jit.block_until_ready s2;
    let t1_f = Value.to_float_exn t1 in
    let t2_f = Value.to_float_exn t2 in
    let expected_s2 =
      Tensor.of_list Float32 [ 2.0s; 3.0s; 4.0s; 5.0s ] |> Value.of_tensor
    in
    check ~label:"donated_s2" ~expected:expected_s2 s2;
    print_s [%message "donated" (t1_f : float) (t2_f : float)];
    Fox_jit.release t1;
    Fox_jit.release t2;
    Fox_jit.release s2);
  run_test "nan_extrema_and_bf16_f32_accum" (fun () ->
    let%fox extrema (a : (Value.t[@shape [ n ]])) (b : (Value.t[@shape [ n ]]))
      : rmax:(Value.t[@shape []])
        * rmin:(Value.t[@shape []])
        * bmax:(Value.t[@shape [ n ]])
        * bmin:(Value.t[@shape [ n ]])
      =
      ( ~rmax:(Value.max a)
      , ~rmin:(Value.min a)
      , ~bmax:(Value.maximum a b)
      , ~bmin:(Value.minimum a b) )
    in
    let extrema_jit = Fox.jit ~client ~result:`Host extrema in
    let a =
      Tensor.of_list Float32 [ 1.0s; Float32.nan; 3.0s; Float32.nan ] |> Value.of_tensor
    in
    let b =
      Tensor.of_list Float32 [ Float32.nan; 2.0s; 1.0s; Float32.nan ] |> Value.of_tensor
    in
    List.iter [ Type.Packed.T Float32; T Bfloat16 ] ~f:(fun (T type_) ->
      let a = eval ~f:(fun () -> Value.cast a type_) in
      let b = eval ~f:(fun () -> Value.cast b type_) in
      let ~rmax:er_max, ~rmin:er_min, ~bmax:eb_max, ~bmin:eb_min =
        eval ~f:(fun () -> (extrema [@fox]) a b)
      in
      let ~rmax, ~rmin, ~bmax, ~bmin = extrema_jit a b in
      List.iter
        [ "rmax", er_max, rmax
        ; "rmin", er_min, rmin
        ; "bmax", eb_max, bmax
        ; "bmin", eb_min, bmin
        ]
        ~f:(fun (label, expected, actual) ->
          let expected = Value.to_tensor_exn expected in
          let actual = Value.to_tensor_exn actual in
          if not (Tensor.allclose ~equal_nan:true expected actual)
          then
            raise_s
              [%message
                "Metal NaN extrema mismatch"
                  (label : string)
                  (expected : Tensor.t)
                  (actual : Tensor.t)]));
    (* 4096 Bfloat16 ones exceed BF16's 256 exact-integer ceiling, verifying Float32
       accumulation inside native BF16 matrix products. *)
    let ones =
      Tensor.init Float32 ~dims:[: 64; 4096 :] ~f:(fun _ -> 1.0s) |> Value.of_tensor
    in
    let ones_t =
      Tensor.init Float32 ~dims:[: 4096; 64 :] ~f:(fun _ -> 1.0s) |> Value.of_tensor
    in
    let f = Fox.jit ~client ~result:`Host matmul_bf16 in
    let actual = f ones ones_t |> Value.to_typed_tensor_exn Float32 in
    let got = Tensor.Typed.get actual [: 0; 0 :] |> Float32.to_float in
    if Float.(abs (got -. 4096.) > 1e-3)
    then raise_s [%message "Metal BF16 matmul did not accumulate in F32" (got : float)])
;;
