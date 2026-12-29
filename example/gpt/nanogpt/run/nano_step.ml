open! Core
open! Ox
open! Fox_core
open! Nano_model

module Opt =
  Fox_optim.Make_with_betas
    (Network)
    (struct
      let beta1 = 0.9
      let beta2 = 0.99
    end)

module State = Opt.State

let init = Opt.init
let state_spec = Fox.Spec.tree (module State)

let rate ~step =
  (* nanoGPT indexes the cosine schedule from zero, Adam updates from one. *)
  let step = step - 1 in
  if step < 100
  then 1e-3 *. Float.of_int (step + 1) /. 101.
  else Fox_optim.cosine_decay ~warmup_steps:100 ~steps:5001 ~peak:1e-3 ~final:1e-4 ~step
;;

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; key : Value.t [@shape []]
    ; learning_rate : Value.t [@shape []]
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ~seed ~step ~windows =
    let key =
      Fox_random.fold_in (Fox_random.key (seed + 1)) step |> Fox_random.device_key
    in
    let learning_rate = Value.of_float ~type_:Float32 (rate ~step) in
    let ~first_moment, ~second_moment = Opt.corrections ~type_:Float32 ~step () in
    { windows; key; learning_rate; first_moment; second_moment }
  ;;
end

let%fox objective
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ?(key : (Value.t[@shape []]) option)
  (weights : Network.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  : (Value.t[@shape []])
  =
  let ~ids, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
  let logits = (Network.forward ~config ~bf16 [@fox]) ?key weights ids in
  (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
;;

let%fox update
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ((~params:weights, ..) as state : (State.t[@fox.spec state_spec]))
  ({ windows; key; learning_rate; first_moment; second_moment } : Batch.t)
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let%fox loss (weights : Network.t) : (Value.t[@shape []]) =
    (objective ~config ~bf16 [@fox]) ~key weights windows
  in
  let ~value:loss, ~gradient:gradients = (Fox.grad_and_value loss [@fox]) weights in
  let gradients = (Opt.clip_by_global_norm ~max_norm:1. [@fox]) gradients in
  let decay_if (shape : Shape.t) = Iarray.length shape.dims >= 2 in
  let corrections = ~first_moment, ~second_moment in
  let state =
    (Opt.adamw ~decay_if ~weight_decay:0.1 () [@fox])
      ~learning_rate
      ~corrections
      ~gradients
      state
  in
  ~state, ~loss
;;

let%expect_test "Shakespeare warmup, peak and final scheduled rate" =
  List.iter [ 1; 100; 101; 5000; 5001 ] ~f:(fun update ->
    let learning_rate =
      Float.round_significant ~significant_digits:9 (rate ~step:update)
    in
    print_s [%message (update : int) (learning_rate : float)]);
  [%expect
    {|
    ((update 1) (learning_rate 9.9009901E-06))
    ((update 100) (learning_rate 0.00099009901))
    ((update 101) (learning_rate 0.001))
    ((update 5000) (learning_rate 0.000100000092))
    ((update 5001) (learning_rate 0.0001))
    |}]
;;

let%expect_test "one compiled AdamW update on a fixed window" =
  let config : Network.Config.t =
    { context = 4; width = 8; heads = 2; layers = 1; vocabulary = 3; dropout = 0. }
  in
  let seed = 1337 in
  let state = Network.create ~config ~seed |> init in
  let windows =
    Tensor.indices [: 0; 1; 2; 1; 0 :]
    |> Tensor.reshape ~dims:[: 1; 5 :]
    |> Value.of_tensor
  in
  let run = Fox.jit ~result:`Host (update ~config ~bf16:false) in
  let ~state, ~loss:before = run state (Batch.create ~seed ~step:1 ~windows) in
  let evaluate = Fox.jit ~result:`Host (objective ~config ~bf16:false) in
  let after = evaluate ?key:None (State.params state) windows in
  let rounded x = Float.round_decimal ~decimal_digits:5 (Value.to_float_exn x) in
  let before = rounded before in
  let after = rounded after in
  print_s [%message (before : float) (after : float)];
  [%expect {| ((before 1.12423) (after 1.12408)) |}]
;;
