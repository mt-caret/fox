open! Core
open! Ox_kernel
open! Fox_core
module Rng = Splittable_random

type t = Rng.t

let key = Rng.of_int

let split t =
  let rng = Rng.copy t in
  let left = Rng.split rng in
  let right = Rng.split rng in
  ~left, ~right
;;

let fold_in t n =
  let rng = Rng.copy t in
  Rng.perturb rng n;
  Rng.split rng
;;

let device_key t =
  Rng.int64_u (Rng.copy t) ~lo:I64.min_value ~hi:I64.max_value |> Value.of_i64
;;

let%fox split_device_key (key : (Value.t[@shape []]))
  : left:(Value.t[@shape []]) * right:(Value.t[@shape []])
  =
  let keys = Value.random_bits ~dims:[: 2 :] key in
  let scalar i =
    Value.slice keys ~dim:0 ~start:i ~stop:(i + 1) |> Value.reshape ~dims:[::]
  in
  ~left:(scalar 0), ~right:(scalar 1)
;;

let normal ?type_ ?(mean = 0.) ?(std = 1.) ~dims t =
  if not (Float.is_finite mean) then invalid_arg "Fox_random.normal: mean must be finite";
  if not (Float.is_finite std && Float.(std >= 0.))
  then invalid_arg "Fox_random.normal: std must be nonnegative and finite";
  Tensor.normal ?type_ ~mean ~std ~dims ~rng:(Rng.copy t) () |> Value.of_tensor
;;

let xavier_normal ?type_ ~fan_in ~fan_out t =
  if fan_in <= 0 || fan_out <= 0
  then invalid_arg "Fox_random.xavier_normal: expected positive widths";
  let std = Float.sqrt (2. /. (Float.of_int fan_in +. Float.of_int fan_out)) in
  normal ?type_ ~std ~dims:[: fan_in; fan_out :] t
;;

let check_rate rate =
  if not Float.(rate >= 0. && rate < 1.)
  then invalid_arg "Fox_random: dropout rate must be in [0, 1)"
;;

let dropout_mask ~rate ~dims t =
  check_rate rate;
  let rng = Rng.copy t in
  (* Sample in row-major order without allocating an index vector per element. *)
  let mask =
    Bigarray.Genarray.create Bigarray.char Bigarray.c_layout (Iarray.to_array dims)
  in
  let flat = Bigarray.reshape_1 mask (Iarray.fold dims ~init:1 ~f:( * )) in
  for i = 0 to Bigarray.Array1.dim flat - 1 do
    flat.{i} <- (if Float.(Rng.unit_float rng < rate) then '\000' else '\001')
  done;
  Tensor.Private.of_char_bigarray mask |> Value.of_typed_tensor
;;

let sample_spec dims = Fox.Spec.tensor (Iarray.to_list dims |> List.map ~f:Fox.Dim.const)

let%fox normal_from_key
  ~(std : (float[@static]))
  ~(dims : (int iarray[@static]))
  (key : (Value.t[@shape []]))
  : (Value.t[@fox.spec sample_spec dims])
  =
  if not (Float.is_finite std && Float.(std >= 0.))
  then invalid_arg "Fox_random.normal_from_key: std must be nonnegative and finite";
  let ~left, ~right = (split_device_key [@fox]) key in
  let words key = Value.cast (Value.random_bits ~dims key) Float32 in
  (* Box–Muller. Scaling the magnitude of a signed word preserves probabilities in the
     tails even in Float32. Only a zero word needs to move up to the smallest nonzero
     magnitude before taking the logarithm. *)
  let signed = Value.scale (words left) 0x1p-63 in
  let minimum = Value.broadcast (Value.scalar_like signed 0x1p-63) ~dims in
  let u = Value.maximum minimum (Value.maximum signed (Value.neg signed)) in
  let radius = Value.sqrt (Value.scale (Value.log u) (-2.)) in
  let theta = Value.scale (words right) (Float.pi *. 0x1p-63) in
  Value.scale (Value.mul radius (Value.cos theta)) std
;;

let%fox dropout_mask_from_key
  ~(rate : (float[@static]))
  ~(dims : (int iarray[@static]))
  (key : (Value.t[@shape []]))
  : (Value.t[@fox.spec sample_spec dims])
  =
  check_rate rate;
  let bits = Value.random_bits ~dims key in
  (* Signed Int64 words are uniform on [-2^63, 2^63). Keep words at or above
     the cutoff, including the minimum word when [rate = 0]. *)
  let cutoff = I64.of_f64 (F64.unbox ((rate -. 0.5) *. 0x1p64)) in
  let cutoff = Value.broadcast (Value.of_i64 cutoff) ~dims in
  Value.eq bits (Value.maximum bits cutoff)
;;

let%fox dropout
  ~(rate : (float[@static]))
  ~(mask : (Value.t[@shape dims]))
  (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  check_rate rate;
  let dims = Value.dims x in
  let on_true = Value.scale x (1. /. (1. -. rate)) in
  let on_false = Value.broadcast (Value.scalar_like x 0.) ~dims in
  Value.select ~mask ~on_true ~on_false
;;
