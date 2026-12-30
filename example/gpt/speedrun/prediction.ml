open! Core
open! Ox
open! Fox_core

let schedule ~count ~step ~steps =
  if count <= 0 || step <= 0 || steps <= 0
  then invalid_arg "Prediction.schedule: expected positive counts and steps";
  (* The record allocates 0.2854, 0.3209 and 0.3931 of the scheduled updates to three
     successive stages, normalized by their sum. Use zero-based progress. *)
  let boundary n = Float.iround_nearest_exn (Float.of_int steps *. (n /. 9994.)) in
  let first, second = boundary 2854., boundary 6063. in
  let i = step - 1 in
  let taper ~start ~stop initial =
    if i >= stop
    then 0.s
    else if i <= start
    then Float32.of_float initial
    else
      Float32.of_float (initial *. Float.of_int (stop - i) /. Float.of_int (stop - start))
  in
  let weights =
    [: 1.s; taper ~start:first ~stop:second 0.5; taper ~start:0 ~stop:first 0.25 :]
  in
  Tensor.init Float32 ~dims:[: count; 3 :] ~f:(fun ix -> weights.:(ix.:(1)))
  |> Value.of_tensor
;;

let%fox align
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  ~(schedule : (Value.t[@shape [ 3 ]]))
  : labels:(Value.t[@shape [ batch; time; 3 ]])
    * weights:(Value.t[@shape [ batch; time; 3 ]])
  =
  let dims = Value.dims inputs in
  let batch, time = dims.:(0), dims.:(1) in
  let shift x ~pad =
    let pad = Value.broadcast pad ~dims:[: batch; 1 :] in
    if time = 1
    then pad
    else Value.concat [ Value.slice x ~dim:1 ~start:1 ~stop:time; pad ] ~dim:1
  in
  let pack ~first ~second ~third =
    let column x = Value.reshape x ~dims:[: batch; time; 1 :] in
    Value.concat [ column first; column second; column third ] ~dim:2
  in
  let next x = shift x ~pad:(Value.of_i64 (I64.of_int 0)) in
  let second = next targets in
  let labels = pack ~first:targets ~second ~third:(next second) in
  (* A target may be BOS itself. Never continue past it. Use raw inputs for the boundary
     test even when targets are indices in a sampled vocabulary. *)
  let bos = Value.broadcast (Value.of_i64 (I64.of_int 50_256)) ~dims in
  let zero = Value.of_float ~type_:Float32 0. in
  let ones = Value.broadcast (Value.of_float ~type_:Float32 1.) ~dims in
  let valid =
    Value.select
      ~mask:(Value.eq inputs bos)
      ~on_true:(Value.broadcast zero ~dims)
      ~on_false:ones
  in
  let second = shift valid ~pad:zero in
  let third = Value.mul second (shift second ~pad:zero) in
  let mask = pack ~first:ones ~second ~third in
  let weights = Value.mul mask (Value.broadcast schedule ~dims:(Value.dims mask)) in
  ~labels, ~weights
;;
