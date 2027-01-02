open! Core
open! Ox
open! Fox_core

type t =
  { embedding : Value.t [@shape [ classes; width ]]
  ; classifier : Value.t [@shape [ width; classes ]]
  ; pointer : Copy_head.t
  }
[@@deriving fox]

let create ~tokens ~width ~seed =
  if tokens < 1 || tokens > Prediction.bos || width < 1
  then invalid_arg "Packed_decoder.create: invalid vocabulary or width";
  let sample stream dims =
    Fox_random.fold_in (Fox_random.key seed) stream
    |> Fox_random.normal ~type_:Float32 ~dims ~std:(1. /. Float.sqrt (Float.of_int width))
  in
  { embedding = sample 1 [: tokens + 1; width :]
  ; classifier = sample 2 [: width; tokens + 1 :]
  ; pointer = Copy_head.create ~width ~depth:width ~seed
  }
;;

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; scale : Value.t [@shape []]
    }
  [@@deriving fox]
end

let prepare ({ embedding; classifier = _; pointer = _ } : t) windows =
  let tokens = (Value.dims embedding).:(0) - 1 in
  let batch, window =
    match Tensor.dims windows with
    | [: batch; window :] when window > 1 -> batch, window
    | _ -> invalid_arg "Packed_decoder: expected rows with a lookahead"
  in
  let targets = ref 0 in
  let ids = Tensor.to_typed_exn Int64 windows in
  for row = 0 to batch - 1 do
    for column = 0 to window - 1 do
      let id = Tensor.Typed.I64.get ids [: row; column :] in
      if I64.O.(id <> I64.of_int Prediction.bos)
      then (
        if I64.O.(id < #0L || id >= I64.of_int tokens)
        then invalid_arg "Packed_decoder: token outside the vocabulary";
        if column > 0 then incr targets)
    done
  done;
  if !targets = 0 then invalid_arg "Packed_decoder: no within-document targets";
  (* The sparse loss takes a mean over physical slots. Average instead over the number of
     primary targets, including the final lookahead if valid. *)
  let scale = Float.of_int (batch * (window - 1)) /. Float.of_int !targets in
  let batch =
    { Batch.windows = Value.of_tensor windows
    ; scale = Value.of_float ~type_:Float32 scale
    }
  in
  ~batch, ~targets:!targets
;;

let%fox loss
  ~(batch : Batch.t)
  ~(schedule : (Value.t[@shape [ 3 ]]))
  ({ embedding; classifier; pointer } : t)
  (memory : (Value.t[@shape [ 1; batch; window - 1; width ]]))
  : (Value.t[@shape []])
  =
  let ~ids:inputs, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) batch.windows in
  let starts = (Prediction.document_starts [@fox]) inputs in
  let dims = Value.dims inputs in
  let last = (Value.dims embedding).:(0) - 1 in
  (* Use a small local vocabulary. The last input row embeds BOS. The last classifier
     column is the copy gate. BOS never appears as a label. *)
  let indices =
    Value.select
      ~mask:starts
      ~on_true:(Value.broadcast (Value.of_i64 (I64.of_int last)) ~dims)
      ~on_false:inputs
  in
  let tokens = Value.gather embedding ~dim:0 ~indices in
  let memory = Value.cast (Value.reshape memory ~dims:(Value.dims tokens)) Float32 in
  let x = Value.add tokens memory in
  let head = Value.reshape x ~dims:[: dims.:(0); dims.:(1); 1; (Value.dims x).:(2) :] in
  let context =
    (Fox_nn.document_attention ~precision:`Highest () [@fox])
      ~document_starts:starts
      ~query:head
      ~key:head
      ~value:head
  in
  let hidden = Value.add x (Value.reshape context ~dims:(Value.dims x)) in
  let logits = Value.matmul ~precision:`Highest hidden classifier in
  let ~labels, ~weights =
    (Prediction.within_documents [@fox]) ~inputs ~targets ~schedule
  in
  let observed = Value.slice labels ~dim:2 ~start:0 ~stop:1 |> Value.reshape ~dims in
  let probability =
    (Copy_head.probability ~window:Row ~bf16:false [@fox])
      ~inputs
      ~observed
      pointer
      hidden
  in
  (Copy_head.joint_loss ~online:false [@fox]) ~probability ~labels ~weights logits
  |> Value.mul batch.scale
;;

let%expect_test "moving one document leaves its gradient contribution intact" =
  let width = 2 in
  let params = create ~tokens:4 ~width ~seed:17 in
  let schedule = Tensor.of_list Float32 [ 1.s; 0.5s; 0.25s ] |> Value.of_tensor in
  let bos = Prediction.bos in
  let row tokens =
    Tensor.indices tokens |> Tensor.reshape ~dims:[: 1; Iarray.length tokens :]
  in
  let show tokens =
    let time = Iarray.length tokens - 1 in
    let ~batch, ~targets = prepare params (row tokens) in
    let%fox objective (memory : (Value.t[@shape [ 1; 1; time; width ]]))
      : (Value.t[@shape []])
      =
      (loss [@fox]) ~batch ~schedule params memory
    in
    let memory =
      Tensor.Typed.F32.create ~dims:[: 1; 1; time; width :] #0.s |> Value.of_typed_tensor
    in
    let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) memory in
    let gradient = Value.to_typed_tensor_exn Float32 gradient in
    let round x = Float.round_decimal ~decimal_digits:4 x in
    (* Undo just the outer mean to compare derivatives at different valid counts. *)
    let sum_gradient =
      List.init time ~f:(fun t ->
        List.init width ~f:(fun i ->
          let dx = Tensor.Typed.get gradient [: 0; 0; t; i :] |> Float32.to_float in
          round (dx *. Float.of_int targets)))
    in
    print_s
      [%message
        (targets : int)
          ~loss:(round (Value.to_float_exn value) : float)
          (sum_gradient : float list list)]
  in
  (* All scored targets belong to the document [BOS; 2; 3; 3]. Change its offset and
     repeat its labels in a previous document. *)
  show [: 3; bos; bos; 2; 3; 3; bos :];
  [%expect
    {|
    ((targets 3) (loss 1.3062)
     (sum_gradient
      ((0 0) (0 0) (-0.4227 -2.036) (-1.362 0.2467) (-1.1302 0.0414) (0 0))))
    |}];
  show [: 2; bos; 2; 3; 3; bos; bos :];
  [%expect
    {|
    ((targets 3) (loss 1.3062)
     (sum_gradient
      ((0 0) (-0.4227 -2.036) (-1.362 0.2467) (-1.1302 0.0414) (0 0) (0 0))))
    |}];
  show [: bos; 2; 3; 3 :];
  [%expect
    {|
    ((targets 3) (loss 1.3062)
     (sum_gradient ((-0.4227 -2.036) (-1.362 0.2467) (-1.1302 0.0414))))
    |}];
  (* Now prepend three scored targets. Their own gradients can change, but the final
     document must contribute the same derivatives. *)
  show [: 1; 0; 3; 2; bos; 2; 3; 3; bos :];
  [%expect
    {|
    ((targets 6) (loss 2.8489)
     (sum_gradient
      ((-3.3022 4.5618) (-1.6569 -1.891) (1.1491 -2.6267) (0 0) (-0.4227 -2.036)
       (-1.362 0.2467) (-1.1302 0.0414) (0 0))))
    |}];
  let open Expect_test_helpers_core in
  require_does_raise (fun () -> ignore (prepare params (row [: 1; bos; bos :])));
  [%expect {| (Invalid_argument "Packed_decoder: no within-document targets") |}];
  require_does_raise (fun () -> ignore (prepare params (row [: 1; 4 :])));
  [%expect {| (Invalid_argument "Packed_decoder: token outside the vocabulary") |}]
;;

let%expect_test "a masked boundary cannot overflow the copy correction" =
  let params =
    { embedding =
        Tensor.of_list2_exn Float32 [ [ 1.s ]; [ 0.s ]; [ 0.s ] ] |> Value.of_tensor
    ; classifier = Tensor.of_list2_exn Float32 [ [ 0.s; 0.s; 500.s ] ] |> Value.of_tensor
    ; pointer = Copy_head.create ~width:1 ~depth:1 ~seed:17
    }
  in
  (* The first slot predicts BOS with a gate logit of 1000. Only BOS -> 1 is scored. *)
  let windows =
    Tensor.indices [: 0; Prediction.bos; 1 :] |> Tensor.reshape ~dims:[: 1; 3 :]
  in
  let ~batch, ~targets = prepare params windows in
  let schedule = Tensor.of_list Float32 [ 1.s; 0.s; 0.s ] |> Value.of_tensor in
  let%fox objective (memory : (Value.t[@shape [ 1; 1; 2; 1 ]])) : (Value.t[@shape []]) =
    (loss [@fox]) ~batch ~schedule params memory
  in
  let memory =
    Tensor.Typed.F32.create ~dims:[: 1; 1; 2; 1 :] #0.s |> Value.of_typed_tensor
  in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) memory in
  let loss = Float.round_decimal (Value.to_float_exn value) ~decimal_digits:5 in
  let gradient =
    let dx = Value.to_typed_tensor_exn Float32 gradient in
    List.init 2 ~f:(fun i ->
      Tensor.Typed.get dx [: 0; 0; i; 0 :]
      |> Float32.to_float
      |> Float.round_decimal ~decimal_digits:3)
  in
  print_s [%message (targets : int) (loss : float) (gradient : float list)];
  [%expect {| ((targets 1) (loss 1.09861) (gradient (0 333.333))) |}]
;;
