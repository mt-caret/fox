open! Core
open! Ox
open! Async
open! Fox_core
module Checkpoint = Checkpoint
module Data = Data

let with_value value ~host ~device =
  match Fox_jit.Private.with_buffer value ~f:device with
  | exception exn -> Deferred.Or_error.of_exn exn
  | None -> Deferred.Or_error.return (host value)
  | Some result -> result
;;

let ready value =
  with_value value ~host:ignore ~device:(fun buffer ~record_download:_ ->
    Openxla_async.ready buffer)
;;

let ready_exn value = ready value |> Deferred.Or_error.ok_exn

let download (buffer @ local) type_ =
  let open Deferred.Or_error.Let_syntax in
  match (type_ : Type.Packed.t) with
  | T Float ->
    let%map array = Openxla_async.to_bigarray buffer ~kind:Bigarray.float64 in
    Tensor.of_typed (Tensor.Private.of_float_bigarray array)
  | T Float32 ->
    let%map array = Openxla_async.to_bigarray buffer ~kind:Bigarray.float32 in
    Tensor.of_typed (Tensor.Private.of_float32_bigarray array)
  | T Bfloat16 ->
    let%map array = Openxla_async.to_bf16_bits buffer in
    Tensor.of_typed (Tensor.Private.of_bfloat16_bigarray array)
  | T Int64 ->
    let%map array = Openxla_async.to_bigarray buffer ~kind:Bigarray.int64 in
    Tensor.of_typed (Tensor.Private.of_int64_bigarray array)
  | T Bool ->
    let%map array = Openxla_async.to_bigarray buffer ~kind:Bigarray.char in
    Tensor.of_typed (Tensor.Private.of_char_bigarray array)
;;

let to_tensor value =
  let type_ = Value.type_ value in
  with_value value ~host:Value.to_tensor_exn ~device:(fun buffer ~record_download ->
    let open Deferred.Or_error.Let_syntax in
    let%map tensor = download buffer type_ in
    record_download ();
    tensor)
;;

let to_tensor_exn value = to_tensor value |> Deferred.Or_error.ok_exn
