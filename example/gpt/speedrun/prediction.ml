open! Core
open! Ox
open! Fox_core

let bos = 50_256

let%fox document_starts (tokens : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let first = Value.broadcast (Value.of_i64 (I64.of_int bos)) ~dims:(Value.dims tokens) in
  Value.eq tokens first
;;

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
  let zero = Value.of_float ~type_:Float32 0. in
  let ones = Value.broadcast (Value.of_float ~type_:Float32 1.) ~dims in
  let valid =
    Value.select
      ~mask:((document_starts [@fox]) inputs)
      ~on_true:(Value.broadcast zero ~dims)
      ~on_false:ones
  in
  let second = shift valid ~pad:zero in
  let third = Value.mul second (shift second ~pad:zero) in
  let mask = pack ~first:ones ~second ~third in
  let weights = Value.mul mask (Value.broadcast schedule ~dims:(Value.dims mask)) in
  ~labels, ~weights
;;

let%fox within_documents
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  ~(schedule : (Value.t[@shape [ 3 ]]))
  : labels:(Value.t[@shape [ batch; time; 3 ]])
    * weights:(Value.t[@shape [ batch; time; 3 ]])
  =
  (* [align] excludes horizons that pass a boundary, but not ones ending at it. The extra
     lookahead is a target only, never an attention or n-gram input. *)
  let ~labels, ~weights = (align [@fox]) ~inputs ~targets ~schedule in
  let dims = Value.dims labels in
  let first = Value.broadcast (Value.of_i64 (I64.of_int bos)) ~dims in
  let zero = Value.broadcast (Value.scalar_like weights 0.) ~dims in
  let weights =
    Value.select ~mask:(Value.eq labels first) ~on_true:zero ~on_false:weights
  in
  let fallback = Value.broadcast (Value.of_i64 (I64.of_int 0)) ~dims in
  let labels =
    Value.select ~mask:(Value.eq weights zero) ~on_true:fallback ~on_false:labels
  in
  ~labels, ~weights
;;

let%expect_test "packed horizons exclude the destination BOS as well as intervening ones" =
  let show tokens =
    let row =
      Tensor.indices tokens
      |> Tensor.reshape ~dims:[: 1; Iarray.length tokens :]
      |> Value.of_tensor
    in
    let schedule = Tensor.of_list Float32 [ 1.s; 0.5s; 0.25s ] |> Value.of_tensor in
    let ~labels, ~weights =
      eval ~f:(fun () ->
        let ~ids:inputs, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) row in
        (within_documents [@fox]) ~inputs ~targets ~schedule)
    in
    print_s
      [%message
        ""
          ~labels:(Value.to_tensor_exn labels : Tensor.t)
          ~weights:(Value.to_tensor_exn weights : Tensor.t)]
  in
  show [: 1; 2; bos; bos; 3; 4; 5; bos :];
  [%expect
    {|
    ((labels (((2 0 0) (0 0 0) (0 0 0) (3 4 5) (4 5 0) (5 0 0) (0 0 0))))
     (weights (((1 0 0) (0 0 0) (0 0 0) (1 0.5 0.25) (1 0.5 0) (1 0 0) (0 0 0)))))
    |}];
  show [: bos; 7 :];
  [%expect {| ((labels (((7 0 0)))) (weights (((1 0 0))))) |}];
  show [: 7; bos :];
  [%expect {| ((labels (((0 0 0)))) (weights (((0 0 0))))) |}]
;;
