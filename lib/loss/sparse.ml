open! Core
open! Ox_kernel
open! Fox_core

let prepare ?ignore_index ~targets logits =
  let dims = Value.dims targets in
  if Iarray.last_exn (Value.dims logits) < 1
     || not (Type.Packed.equal (Value.type_ targets) (T Int64))
  then invalid_arg "Fox_loss.Sparse: expected Int64 labels and at least one class";
  let cast x =
    match Type.Packed.float_exn (Value.type_ logits) with
    | Float -> Value.cast x Float
    | Float32 -> Value.cast x Float32
    | Bfloat16 -> Value.cast x Bfloat16
  in
  match ignore_index with
  | None ->
    let n = Iarray.fold dims ~init:1 ~f:( * ) in
    targets, cast, fun x -> Value.scale (Value.sum x) (1. /. Float.of_int (Int.max n 1))
  | Some i ->
    let label n = Value.broadcast (Value.of_i64 (I64.of_int n)) ~dims in
    let mask = Value.eq targets (label i) in
    let clean = Value.select ~mask ~on_true:(label 0) ~on_false:targets in
    let zero = Value.scalar_like logits 0. |> Value.broadcast ~dims in
    let one = Value.scalar_like logits 1. in
    let exclude x = Value.select ~mask ~on_true:zero ~on_false:x in
    let count = Value.sum (exclude (Value.broadcast one ~dims)) in
    clean, cast, fun x -> Value.div (Value.sum (exclude x)) (Value.maximum one count)
;;

let%fox cross_entropy
  ~(ignore_index : (int option[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let targets, _, mean = prepare ?ignore_index ~targets logits in
  let dims = Value.dims targets in
  let indices = Value.reshape targets ~dims:(Iarray.append dims [: 1 :]) in
  let classes = `Just (Nonempty_list.singleton (-1)) in
  let max = Value.max logits ~dims:classes ~keep_dims:true in
  let shifted = Value.sub logits (Value.broadcast max ~dims:(Value.dims logits)) in
  let chosen = Value.take_along_axis shifted ~dim:(-1) ~indices |> Value.reshape ~dims in
  let log_z = Value.sum (Value.exp shifted) ~dims:classes |> Value.log in
  mean (Value.sub log_z chosen)
;;

let%fox accuracy
  ~(ignore_index : (int option[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let targets, cast, mean = prepare ?ignore_index ~targets logits in
  Value.eq (Value.argmax logits ~dim:(-1)) targets |> cast |> mean
;;

let cross_entropy ?ignore_index ~targets logits =
  (cross_entropy ~ignore_index [@fox]) ~targets logits
;;

let accuracy ?ignore_index ~targets logits =
  (accuracy ~ignore_index [@fox]) ~targets logits
;;
