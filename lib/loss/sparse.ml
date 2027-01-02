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
    let is_indicator = Type.Packed.equal (Value.type_ x) (T Bool) in
    let cast_bool type_ = if is_indicator then Value.cast x type_ else x in
    (* The online loss widens to Float32. Accuracy casts its boolean indicators to the
       precision of the original logits. *)
    let type_ = if is_indicator then Value.type_ logits else Value.type_ x in
    match Type.Packed.float_exn type_ with
    | Float -> f (cast_bool Float)
    | Float32 -> f (cast_bool Float32)
    | Bfloat16 -> Value.cast (f (Value.cast x Float32)) Bfloat16
  in
  match ignore_index with
  | None ->
    let n = Iarray.fold dims ~init:1 ~f:( * ) in
    ( ~targets
    , ~mask:None
    , ~mean:(mean ~f:(fun x ->
               Value.scale (Value.sum x) (1. /. Float.of_int (Int.max n 1)))) )
  | Some i ->
    let label n = Value.broadcast (Value.of_i64 (I64.of_int n)) ~dims in
    let mask = Value.eq targets (label i) in
    let clean = Value.select ~mask ~on_true:(label 0) ~on_false:targets in
    ( ~targets:clean
    , ~mask:(Some mask)
    , ~mean:(mean ~f:(fun x ->
               let zero = Value.scalar_like x 0. |> Value.broadcast ~dims in
               let one = Value.scalar_like x 1. in
               let exclude x = Value.select ~mask ~on_true:zero ~on_false:x in
               let count = Value.sum (exclude (Value.broadcast one ~dims)) in
               Value.div (Value.sum (exclude x)) (Value.maximum one count))) )
;;

let%fox soft_cap ~(limit : (float[@static])) (logits : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Fox_jit.Private.soft_cap logits ~limit
;;

let%fox online_log_softmax (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape rows @ [ classes ]])
  =
  Fox_jit.Private.online_log_softmax logits
;;

let%fox log_probabilities
  ~(online : (bool[@static]))
  ?(limit : (float option[@static]))
  (() : (unit[@static]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape rows @ [ classes ]])
  =
  let logits =
    match limit with
    | None -> logits
    | Some limit -> (soft_cap ~limit [@fox]) logits
  in
  match online with
  | false -> Value.log_softmax logits ~dim:(-1)
  | true ->
    if Iarray.mem (Value.dims logits) 0 ~equal:Int.equal
    then Value.cast logits Float32
    else (online_log_softmax [@fox]) logits
;;

let%fox negative_log_likelihood
  ~(online : (bool[@static]))
  ?(soft_cap : (float option[@static]))
  ?(ignore_index : (int option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let ~targets, ~mask, ~mean = prepare ?ignore_index ~targets logits in
  let dims = Value.dims targets in
  (* A zero cotangent cannot suppress NaNs in the log-softmax pullback. Replace ignored
     rows before normalizing, using the same mask as the reduction. *)
  let logits =
    match mask with
    | None -> logits
    | Some mask ->
      let mask = Value.reshape mask ~dims:(Iarray.append dims [: 1 :]) in
      let dims = Value.dims logits in
      Value.select
        ~mask:(Value.broadcast mask ~dims)
        ~on_true:(Value.broadcast (Value.scalar_like logits 0.) ~dims)
        ~on_false:logits
  in
  let log_probabilities = (log_probabilities ~online ?limit:soft_cap () [@fox]) logits in
  let indices = Value.reshape targets ~dims:(Iarray.append dims [: 1 :]) in
  log_probabilities
  |> Value.take_along_axis ~dim:(-1) ~indices
  |> Value.reshape ~dims
  |> Value.neg
  |> mean
;;

let%fox cross_entropy
  ?(ignore_index : (int option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  (negative_log_likelihood ~online:false ?ignore_index () [@fox]) ~targets logits
;;

let%fox online_cross_entropy
  ?(soft_cap : (float option[@static]))
  ?(ignore_index : (int option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  if not (Type.Packed.equal (Value.type_ logits) (T Bfloat16))
  then invalid_arg "Fox_loss.Sparse.online_cross_entropy: expected Bfloat16 logits";
  (negative_log_likelihood ~online:true ?soft_cap ?ignore_index () [@fox]) ~targets logits
;;

let%fox weighted_cross_entropy
  ?(online : (bool[@static]) = false)
  ?(soft_cap : (float option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows @ [ choices ]]))
  ~(weights : (Value.t[@shape rows @ [ choices ]]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let dims = Value.dims logits in
  if Iarray.last_exn dims < 1 || Iarray.last_exn (Value.dims targets) < 1
  then invalid_arg "Fox_loss.Sparse.weighted_cross_entropy: expected targets and classes";
  let rows =
    Iarray.subo dims ~len:(Iarray.length dims - 1) |> Iarray.fold ~init:1 ~f:Int.( * )
  in
  let log_p = (log_probabilities ~online ?limit:soft_cap () [@fox]) logits in
  let selected = Value.take_along_axis log_p ~dim:(-1) ~indices:targets in
  let total = Value.mul selected weights |> Value.sum in
  Value.scale total (-1. /. Float.of_int (Int.max rows 1))
;;

let%fox accuracy
  ?(ignore_index : (int option[@static]))
  (() : (unit[@static]))
  ~(targets : (Value.t[@shape rows]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let ~targets, ~mask:_, ~mean = prepare ?ignore_index ~targets logits in
  Value.eq (Value.argmax logits ~dim:(-1)) targets |> mean
;;
