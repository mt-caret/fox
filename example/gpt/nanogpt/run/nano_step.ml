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

module Gpt2_opt =
  Fox_optim.Make_with_betas
    (Network)
    (struct
      let beta1 = 0.9
      let beta2 = 0.95
    end)

module State = Opt.State

let init = Opt.init
let state_spec = Fox.Spec.tree (module State)

module Preset = struct
  type t =
    | Shakespeare
    | Gpt2
  [@@deriving sexp_of]

  let steps = function
    | Shakespeare -> 5000
    | Gpt2 -> 600_000
  ;;

  let rate t ~step =
    (* nanoGPT indexes the cosine schedule from zero, Adam updates from one. *)
    let step = step - 1 in
    let ~warmup_steps, ~peak, ~final =
      match t with
      | Shakespeare -> ~warmup_steps:100, ~peak:1e-3, ~final:1e-4
      | Gpt2 -> ~warmup_steps:2000, ~peak:6e-4, ~final:6e-5
    in
    if step < warmup_steps
    then peak *. Float.of_int (step + 1) /. Float.of_int (warmup_steps + 1)
    else Fox_optim.cosine_decay ~warmup_steps ~steps:(steps t + 1) ~peak ~final ~step
  ;;
end

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; key : (Value.t option[@fox.spec Fox.Spec.option Fox.Spec.scalar])
    }
  [@@deriving fox]

  let create ~dropout ~seed ~step ~windows =
    let key =
      if Float.equal dropout 0.
      then None
      else
        Some (Fox_random.fold_in (Fox_random.key (seed + 1)) step |> Fox_random.device_key)
    in
    { windows; key }
  ;;
end

module Schedule = struct
  type t =
    { learning_rate : Value.t [@shape []]
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ~preset ~step =
    let learning_rate = Value.of_float ~type_:Float32 (Preset.rate preset ~step) in
    let corrections =
      match preset with
      | Shakespeare -> Opt.corrections
      | Gpt2 -> Gpt2_opt.corrections
    in
    let ~first_moment, ~second_moment = corrections ~type_:Float32 ~step () in
    { learning_rate; first_moment; second_moment }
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
  match config.online_loss with
  | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
  | true ->
    (Fox_loss.Sparse.online_cross_entropy () [@fox]) ~targets (Value.cast logits Bfloat16)
;;

module Accumulator = struct
  type t =
    { loss : Value.t [@shape []]
    ; gradients : Network.t
    }
  [@@deriving fox]

  let leaves t = tree_of_t t |> Value_tree.flatten

  let%fox zeros (weights : Network.t) : t =
    let tree = Network.tree_of_t weights in
    let zero = Value.of_float ~type_:Float32 0. in
    let gradients =
      Value_tree.flatten tree
      |> List.map ~f:(fun weight -> Value.broadcast zero ~dims:(Value.dims weight))
      |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
      |> Network.t_of_tree
    in
    { loss = zero; gradients }
  ;;

  let%fox add ~(previous : t) ({ loss; gradients } : t) : t =
    let tree = Network.tree_of_t gradients in
    let gradients =
      List.map2_exn
        (Value_tree.flatten (Network.tree_of_t previous.gradients))
        (Value_tree.flatten tree)
        ~f:Value.add
      |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
      |> Network.t_of_tree
    in
    { loss = Value.add previous.loss loss; gradients }
  ;;
end

let%fox differentiate
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(microbatches : (int[@static]))
  (weights : Network.t)
  ({ windows; key } : Batch.t)
  : Accumulator.t
  =
  let%fox loss (weights : Network.t) : (Value.t[@shape []]) =
    let loss = (objective ~config ~bf16 [@fox]) ?key weights windows in
    if microbatches = 1
    then loss
    else Value.div loss (Value.of_float ~type_:Float32 (Float.of_int microbatches))
  in
  let ~value:loss, ~gradient:gradients = (Fox.grad_and_value loss [@fox]) weights in
  { loss; gradients }
;;

let%fox apply
  ~(preset : (Preset.t[@static]))
  (state : (State.t[@fox.spec state_spec]))
  (gradients : Network.t)
  ({ learning_rate; first_moment; second_moment } : Schedule.t)
  : (State.t[@fox.spec state_spec])
  =
  let gradients = (Opt.clip_by_global_norm ~max_norm:1. [@fox]) gradients in
  let decay_if (shape : Shape.t) = Iarray.length shape.dims >= 2 in
  let corrections = ~first_moment, ~second_moment in
  let adamw =
    match preset with
    | Shakespeare -> Opt.adamw
    | Gpt2 -> Gpt2_opt.adamw
  in
  (adamw ~decay_if ~weight_decay:0.1 () [@fox])
    ~learning_rate
    ~corrections
    ~gradients
    state
;;

let%fox update
  ~(preset : (Preset.t[@static]))
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ((~params:weights, ..) as state : (State.t[@fox.spec state_spec]))
  (batch : Batch.t)
  (schedule : Schedule.t)
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let { Accumulator.loss; gradients } =
    (differentiate ~config ~bf16 ~microbatches:1 [@fox]) weights batch
  in
  ~state:((apply ~preset [@fox]) state gradients schedule), ~loss
;;

let%fox accumulate
  ~(config : (Network.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(microbatches : (int[@static]))
  (weights : Network.t)
  (previous : Accumulator.t)
  (batch : Batch.t)
  : Accumulator.t
  =
  (differentiate ~config ~bf16 ~microbatches [@fox]) weights batch
  |> (Accumulator.add [@fox]) ~previous
;;

let%fox finish
  ~(preset : (Preset.t[@static]))
  (state : (State.t[@fox.spec state_spec]))
  ({ loss; gradients } : Accumulator.t)
  (schedule : Schedule.t)
  : state:(State.t[@fox.spec state_spec]) * next:Accumulator.t * loss:(Value.t[@shape []])
  =
  let state = (apply ~preset [@fox]) state gradients schedule in
  let next = (Accumulator.zeros [@fox]) gradients in
  ~state, ~next, ~loss
;;

let leaves state = Value_tree.flatten (State.tree_of_t state)

let with_update
  ?transfers
  ~preset
  ~client
  ~config
  ~bf16
  ~microbatches
  ~seed
  ~batch
  ~initial
  ~f
  ()
  =
  if microbatches < 1 then invalid_arg "Expected a positive microbatch count";
  let inputs ~step =
    Batch.create ~dropout:config.Network.Config.dropout ~seed ~step ~windows:(batch ~step)
  in
  match microbatches with
  | 1 ->
    let run =
      Fox.jit
        ?transfers
        ~client
        ~dispatch:`Async
        ~pack_scalars:true
        ~donate:(fun (state, _, _) -> leaves state)
        (update ~preset ~config ~bf16)
    in
    f ~update:(fun state ~step ->
      run state (inputs ~step) (Schedule.create ~preset ~step))
  | _ ->
    let add =
      Fox.jit
        ?transfers
        ~client
        ~dispatch:`Async
        ~donate:(fun (_, previous, _) -> Accumulator.leaves previous)
        (accumulate ~config ~bf16 ~microbatches)
    in
    let apply =
      Fox.jit
        ?transfers
        ~client
        ~dispatch:`Async
        ~pack_scalars:true
        ~donate:(fun (state, sums, _) -> leaves state @ Accumulator.leaves sums)
        (finish ~preset)
    in
    let sums =
      ref (Fox.jit ?transfers ~client Accumulator.zeros (State.params initial))
    in
    let update state ~step =
      let weights = State.params state in
      for i = 1 to microbatches do
        let inputs = inputs ~step:(((step - 1) * microbatches) + i) in
        sums := add weights !sums inputs
      done;
      let ~state, ~next, ~loss = apply state !sums (Schedule.create ~preset ~step) in
      sums := next;
      ~state, ~loss
    in
    Exn.protect
      ~f:(fun () -> f ~update)
      ~finally:(fun () -> List.iter (Accumulator.leaves !sums) ~f:Fox_jit.release)
;;

let%expect_test "Shakespeare warmup, peak and final scheduled rate" =
  let show update =
    let learning_rate =
      Float.round_significant ~significant_digits:9 (Preset.rate Shakespeare ~step:update)
    in
    print_s [%message (update : int) (learning_rate : float)]
  in
  show 1;
  [%expect {| ((update 1) (learning_rate 9.9009901E-06)) |}];
  show 100;
  [%expect {| ((update 100) (learning_rate 0.00099009901)) |}];
  show 101;
  [%expect {| ((update 101) (learning_rate 0.001)) |}];
  show 5000;
  [%expect {| ((update 5000) (learning_rate 0.000100000092)) |}];
  show 5001;
  [%expect {| ((update 5001) (learning_rate 0.0001)) |}]
;;

let%expect_test "one compiled AdamW update on a fixed window" =
  let config : Network.Config.t =
    { context = 4
    ; width = 8
    ; heads = 2
    ; layers = 1
    ; vocabulary = 3
    ; fused_attention = false
    ; fused_layer_norm = false
    ; online_loss = false
    ; dropout = 0.
    }
  in
  let seed = 1337 in
  let state = Network.create ~config ~seed |> init in
  let windows =
    Tensor.indices [: 0; 1; 2; 1; 0 :]
    |> Tensor.reshape ~dims:[: 1; 5 :]
    |> Value.of_tensor
  in
  let run = Fox.jit ~result:`Host (update ~preset:Shakespeare ~config ~bf16:false) in
  let ~state, ~loss:before =
    run
      state
      (Batch.create ~dropout:config.dropout ~seed ~step:1 ~windows)
      (Schedule.create ~preset:Shakespeare ~step:1)
  in
  let evaluate = Fox.jit ~result:`Host (objective ~config ~bf16:false) in
  let after = evaluate ?key:None (State.params state) windows in
  let rounded x = Float.round_decimal ~decimal_digits:5 (Value.to_float_exn x) in
  let before = rounded before in
  let after = rounded after in
  print_s [%message (before : float) (after : float)];
  [%expect {| ((before 1.12423) (after 1.12408)) |}]
;;

let%expect_test "accumulated updates agree with full batches including both Adam moments" =
  let config : Network.Config.t =
    { context = 4
    ; width = 8
    ; heads = 2
    ; layers = 1
    ; vocabulary = 3
    ; dropout = 0.
    ; fused_attention = false
    ; fused_layer_norm = false
    ; online_loss = false
    }
  in
  let client = Openxla.Client.cpu () in
  let seed = 1337 in
  let initial = Network.create ~config ~seed |> init in
  let run microbatches =
    let batch_size = 3 / microbatches in
    let batch ~step =
      Tensor.Typed.I64.init_flat ~dims:[: batch_size; 5 :] ~f:(fun i ->
        let j = ((step - 1) * batch_size * 5) + i in
        I64.of_int ((j + (j / 4)) % 3))
      |> Value.of_typed_tensor
    in
    let initial = Gpt.Device_state.upload (module State) ~client initial in
    let transfers = Fox_jit.Transfers.create () in
    let final, losses =
      with_update
        ~preset:Shakespeare
        ~transfers
        ~client
        ~config
        ~bf16:false
        ~microbatches
        ~seed
        ~batch
        ~initial
        ~f:(fun ~update ->
          List.fold_map [ 1; 2 ] ~init:initial ~f:(fun state step ->
            let ~state, ~loss = update state ~step in
            let value = Value.to_float_exn loss in
            Fox_jit.release loss;
            state, Float.round_decimal ~decimal_digits:5 value))
        ()
    in
    let uploads = Fox_jit.Transfers.uploaded_elements transfers in
    let downloads = Fox_jit.Transfers.downloaded_elements transfers in
    print_s
      [%message
        (microbatches : int) (losses : float list) (uploads : int) (downloads : int)];
    List.map (leaves final) ~f:(fun value ->
      let tensor = Value.to_tensor_exn value in
      Fox_jit.release value;
      tensor)
  in
  let full = run 1 in
  [%expect {| ((microbatches 1) (losses (1.11898 1.13667)) (uploads 36) (downloads 2)) |}];
  let accumulated = run 3 in
  [%expect {| ((microbatches 3) (losses (1.11898 1.13667)) (uploads 36) (downloads 2)) |}];
  List.iter2_exn full accumulated ~f:(fun expected actual ->
    if not (Tensor.allclose expected actual)
    then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)])
;;

let%expect_test "GPT-2 warmup, peak, midpoint and final scheduled rate" =
  let show update =
    let { Schedule.learning_rate; first_moment; second_moment } =
      Schedule.create ~preset:Gpt2 ~step:update
    in
    let rounded x =
      Float.round_significant ~significant_digits:6 (Value.to_float_exn x)
    in
    print_s
      [%message
        (update : int)
          ~rate:(rounded learning_rate : float)
          ~correct_m:(rounded first_moment : float)
          ~correct_v:(rounded second_moment : float)]
  in
  show 1;
  [%expect {| ((update 1) (rate 2.9985E-07) (correct_m 10) (correct_v 20)) |}];
  show 2000;
  [%expect {| ((update 2000) (rate 0.0005997) (correct_m 1) (correct_v 1)) |}];
  show 2001;
  [%expect {| ((update 2001) (rate 0.0006) (correct_m 1) (correct_v 1)) |}];
  show 301001;
  [%expect {| ((update 301001) (rate 0.00033) (correct_m 1) (correct_v 1)) |}];
  show 600001;
  [%expect {| ((update 600001) (rate 6E-05) (correct_m 1) (correct_v 1)) |}]
;;
