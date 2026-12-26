open! Core
open! Ox_kernel
open! Fox_core

let with_file f =
  let path = Filename_unix.temp_file "training" ".ckpt" in
  Exn.protect ~f:(fun () -> f path) ~finally:(fun () -> Core_unix.unlink path)
;;

let%test_unit "a restored AdamW state gives the same next update" =
  let module Optim = Fox_optim.Make (Value) in
  let update state step =
    let learning_rate = Value.of_f32 #0.01s in
    let gradients = Fox_random.normal ~type_:Float32 ~dims:[::] (Fox_random.key step) in
    let corrections = Fox_optim.corrections ~type_:Float32 ~step () in
    eval ~f:(fun () ->
      Optim.adamw ~learning_rate ~gradients ~corrections ~weight_decay:0.1 state)
  in
  let state = update (Optim.init (Value.of_f32 #2.s)) 1 in
  with_file (fun path ->
    Fox_checkpoint.save (module Optim.State) ~path ~step:1 ~seed:42 state;
    let like = Optim.init (Value.of_f32 #0.s) in
    let step, seed, resumed = Fox_checkpoint.load (module Optim.State) ~path ~like in
    [%test_eq: int * int] (step, seed) (1, 42);
    let bits v = Value.to_f32_exn v |> F32.box |> Float32.to_bits in
    let next s =
      let w, (m, v) = update s (step + 1) in
      bits w, bits m, bits v
    in
    [%test_eq: int32 * int32 * int32] (next state) (next resumed))
;;

let%test_unit "large payloads preserve Int64 and Bool across chunk boundaries" =
  let size = 65537 in
  let flags = Tensor.init Bool ~dims:[: size :] ~f:(fun i -> i.:(0) % 3 = 0) in
  let ids =
    Tensor.init Int64 ~dims:[: size :] ~f:(fun i -> Int64.(max_value - of_int i.:(0)))
  in
  let like = Value.of_tensor flags, Value.of_tensor ids in
  with_file (fun path ->
    Fox_checkpoint.save (module Value.Tuple2) ~path ~step:123 ~seed:(-10) like;
    let _, _, (out_flags, out_ids) =
      Fox_checkpoint.load (module Value.Tuple2) ~path ~like
    in
    assert (Tensor.allclose flags (Value.to_tensor_exn out_flags));
    assert (Tensor.allclose ids (Value.to_tensor_exn out_ids)))
;;

let%test_unit "failed saves leave the previous file intact and invalid loads raise" =
  with_file (fun path ->
    let like = Value.of_float (-0.) in
    let device = Fox_jit.device_put like in
    let save v = Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 v in
    save device;
    Fox_jit.release device;
    assert (Exn.does_raise (fun () -> save device));
    let load like = Fox_checkpoint.load (module Value) ~path ~like in
    let _, _, actual = load like in
    [%test_eq: int64] (Int64.bits_of_float (Value.to_float_exn actual)) Int64.min_value;
    assert (Exn.does_raise (fun () -> load (Value.of_f32 #0.s)));
    assert (Exn.does_raise (fun () -> load (Value.of_tensor (Tensor.zeros ~dims:[: 1 :]))));
    let data = In_channel.read_all path in
    List.iter
      [ String.drop_suffix data 1; data ^ "!"; "garbage" ]
      ~f:(fun data ->
        Out_channel.write_all path ~data;
        assert (Exn.does_raise (fun () -> load like))))
;;

let%test_unit "bfloat16 checkpoints preserve NaN payloads, optimizer requires master \
               weights"
  =
  let weight = Value.of_bfloat16 (Bfloat16.of_bits_exn 0xffc1) in
  with_file (fun path ->
    Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 weight;
    let _, _, result = Fox_checkpoint.load (module Value) ~path ~like:weight in
    [%test_eq: int] (Bfloat16.to_bits (Value.to_bfloat16_exn result)) 0xffc1);
  let module Optim = Fox_optim.Make (Value) in
  assert (Exn.does_raise (fun () -> Optim.init weight))
;;
