open! Core
open! Ox_kernel
open! Fox_core

let prepare ?ignore_index ~targets logits =
  let dims = Value.dims targets in
  if Iarray.last_exn (Value.dims logits) < 1
     || not (Type.Packed.equal (Value.type_ targets) (T Int64))
  then invalid_arg "Fox_loss.Sparse: expected Int64 labels and at least one class";
  (* Retain exact counts through the division even for batch sizes such as 257, which
     would round to 256 as a Bfloat16 scalar. *)
  let mean ~f x =
    let cast_bool type_ =
      match Value.type_ x with
      | T Bool -> Value.cast x type_
      | _ -> x
    in
    match Type.Packed.float_exn (Value.type_ logits) with
    | Float -> f (cast_bool Float)
    | Float32 -> f (cast_bool Float32)
    | Bfloat16 -> Value.cast (f (Value.cast x Float32)) Bfloat16
  in
  match ignore_index with
  | None ->
    let n = Iarray.fold dims ~init:1 ~f:( * ) in
    ( ~targets
    , ~mean:(mean ~f:(fun x ->
               Value.scale (Value.sum x) (1. /. Float.of_int (Int.max n 1)))) )
  | Some i ->
    let label n = Value.broadcast (Value.of_i64 (I64.of_int n)) ~dims in
    let mask = Value.eq targets (label i) in
    let clean = Value.select ~mask ~on_true:(label 0) ~on_false:targets in
    ( ~targets:clean
    , ~mean:(mean ~f:(fun x ->
               let zero = Value.scalar_like x 0. |> Value.broadcast ~dims in
               let one = Value.scalar_like x 1. in
               let exclude x = Value.select ~mask ~on_true:zero ~on_false:x in
               let count = Value.sum (exclude (Value.broadcast one ~dims)) in
               Value.div (Value.sum (exclude x)) (Value.maximum one count))) )
;;

let%fox cross_entropy
  ?(ignore_index : (int option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let ~targets, ~mean = prepare ?ignore_index ~targets logits in
  let dims = Value.dims targets in
  let indices = Value.reshape targets ~dims:(Iarray.append dims [: 1 :]) in
  Value.log_softmax logits ~dim:(-1)
  |> Value.take_along_axis ~dim:(-1) ~indices
  |> Value.reshape ~dims
  |> Value.neg
  |> mean
;;

let%fox accuracy
  ?(ignore_index : (int option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let ~targets, ~mean = prepare ?ignore_index ~targets logits in
  Value.eq (Value.argmax logits ~dim:(-1)) targets |> mean
;;
