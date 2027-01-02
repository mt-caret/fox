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
    Smoke_check.float32 ~label:"matmul_f32" ~atol:1e-4 ~expected ~actual);
  run_test "matmul_bf16" (fun () ->
    let expected = eval ~f:(fun () -> (matmul_bf16 [@fox]) a b) in
    let f = Fox.jit ~client ~result:`Host matmul_bf16 in
    let actual = f a b in
    Smoke_check.float32 ~label:"matmul_bf16" ~atol:1e-2 ~expected ~actual);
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
    Smoke_check.float32 ~label:"value" ~atol:1e-3 ~expected:ev ~actual:value;
    Smoke_check.float32 ~label:"dq" ~atol:1e-3 ~expected:edq ~actual:dq;
    Smoke_check.float32 ~label:"dk" ~atol:1e-3 ~expected:edk ~actual:dk;
    Smoke_check.float32 ~label:"dv" ~atol:1e-3 ~expected:edv ~actual:dv);
  run_test "dropout_mask_splitmix64" (fun () ->
    let key = Fox_random.key 42 |> Fox_random.device_key in
    let expected = eval ~f:(fun () -> (dropout_mask [@fox]) key) in
    let compiled = Fox.jit ~client ~result:`Host dropout_mask in
    let actual = compiled key in
    Smoke_check.exact ~label:"dropout_mask" ~expected ~actual);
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
    Smoke_check.float32 ~label:"donated_s2" ~atol:1e-4 ~expected:expected_s2 ~actual:s2;
    if not Float.(t1_f = 12. && t2_f = 14.)
    then raise_s [%message "Unexpected donated totals" (t1_f : float) (t2_f : float)];
    print_s [%message "donated" (t1_f : float) (t2_f : float)];
    Fox_jit.release t1;
    Fox_jit.release t2;
    Fox_jit.release s2)
;;
