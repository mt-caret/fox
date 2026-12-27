open! Core
open! Fox_core
open! Fox_models

type t = Task : 'a Training.t * (unit -> 'a Training.t) -> t

(* Trace once to discover each parameter's shape without executing the model. A shared
   weight has one entry and receives gradients from all its uses. *)
let initialize ~forward input =
  let weights = ref Int.Map.empty in
  let params ~seed dims =
    match Map.find !weights seed with
    | Some w ->
      [%test_eq: int iarray] (Value.dims w) dims;
      w
    | None ->
      let w =
        match dims with
        | [: _ :] -> Tensor.zeros_of_shape { dims; type_ = T Float32 } |> Value.of_tensor
        | _ ->
          let fan_in = dims.:(Iarray.length dims - 2) in
          let std = 1. /. Float.sqrt (Float.of_int fan_in) in
          Fox_random.normal ~type_:Float32 ~std ~dims (Fox_random.key seed)
      in
      weights := Map.set !weights ~key:seed ~data:w;
      w
  in
  let forward = forward ~params in
  let input_spec = Fox.Fn.input forward in
  let in_tree_def = Fox.Spec.tree_of_t input_spec input |> Value_tree.to_def in
  let (_ : Value.t Expr.t) = Fox.Fn.trace forward ~in_tree_def in
  ~params:!weights, ~input_spec
;;

type metrics =
  { loss : float
  ; accuracy : float
  }
[@@deriving sexp_of]

let metrics (~loss, ~accuracy) =
  let loss = Value.to_float_exn loss in
  if not (Float.is_finite loss) then raise_s [%message "Non-finite loss" (loss : float)];
  { loss; accuracy = Value.to_float_exn accuracy }
;;

let train_model
  (type a)
  ~client
  ~steps
  ~check
  ({ forward; train; validation; steps = default_steps; learning_rate } : a Training.t)
  =
  let steps = Option.value steps ~default:default_steps in
  let ((~inputs, ~targets:_) as first) = train 0 in
  let ~params:initial, ~input_spec = initialize ~forward inputs in
  let module Params = struct
    type t = Value.t Int.Map.t

    let tree_of_t t =
      Map.to_alist t
      |> List.map ~f:(fun (seed, w) -> Int.to_string seed, Value.tree_of_t w)
      |> String.Map.of_alist_exn
      |> Value_tree.node
    ;;

    let t_of_tree tree =
      Map.mapi initial ~f:(fun ~key ~data:_ ->
        Value_tree.get_exn tree (Int.to_string key) |> Value.t_of_tree)
    ;;
  end
  in
  let module Optim = Fox_optim.Make (Params) in
  let module State = Optim.State in
  let params_spec = Fox.Spec.tree (module Params) in
  let state_spec = Fox.Spec.tree (module State) in
  let predict weights =
    let params ~seed dims =
      let w = Map.find_exn weights seed in
      [%test_eq: int iarray] (Value.dims w) dims;
      w
    in
    forward ~params
  in
  let%fox step
    ((~params:weights, ~first_moment:_, ~second_moment:_) as state :
      (State.t[@fox.spec state_spec]))
    ((~inputs, ~targets) :
      inputs:(a[@fox.spec input_spec]) * targets:(Value.t[@shape prefix]))
    (corrections : first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
    =
    let%fox objective (weights : (Params.t[@fox.spec params_spec])) : (Value.t[@shape []])
      =
      let logits = (predict weights [@fox]) inputs in
      (Training.sparse_loss [@fox]) ~targets logits
    in
    let ~value:loss, ~gradient:gradients =
      (Fox.grad_and_value objective [@fox]) weights
    in
    let learning_rate = Value.of_float ~type_:Float32 learning_rate in
    let state = (Optim.adam () [@fox]) ~learning_rate ~gradients ~corrections state in
    ~state, ~loss
  in
  let%fox evaluate
    (weights : (Params.t[@fox.spec params_spec]))
    ((~inputs, ~targets) :
      inputs:(a[@fox.spec input_spec]) * targets:(Value.t[@shape prefix]))
    : loss:(Value.t[@shape []]) * accuracy:(Value.t[@shape []])
    =
    let logits = (predict weights [@fox]) inputs in
    let loss = (Training.sparse_loss [@fox]) ~targets logits in
    let accuracy = (Training.sparse_accuracy [@fox]) ~targets logits in
    ~loss, ~accuracy
  in
  let buffers state = State.tree_of_t state |> Value_tree.flatten in
  let update = Fox.jit ~client ~donate:(fun (state, _, _) -> buffers state) step in
  let evaluate = Fox.jit ~client ~result:`Host evaluate in
  let uploaded = ref [] in
  let upload w =
    let device = Fox_jit.device_put ~client w in
    uploaded := device :: !uploaded;
    device
  in
  let state =
    let ~params, ~first_moment, ~second_moment = Optim.init initial in
    let upload = Map.map ~f:upload in
    match
      ( ~params:(upload params)
      , ~first_moment:(upload first_moment)
      , ~second_moment:(upload second_moment) )
    with
    | state -> ref state
    | exception exn ->
      List.iter !uploaded ~f:Fox_jit.release;
      raise exn
  in
  let measure batch = metrics (evaluate (State.params !state) batch) in
  Exn.protect
    ~finally:(fun () -> List.iter (buffers !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      let before = measure validation in
      let parameters =
        Map.sum (module Int) initial ~f:(fun w -> Tensor.length (Value.to_tensor_exn w))
      in
      print_s
        [%message
          "Adam"
            ~device:(Openxla.Client.device_kind client : string)
            (parameters : int)
            (steps : int)
            (learning_rate : float)
            (before : metrics)];
      for i = 1 to steps do
        let corrections = Optim.corrections ~type_:Float32 ~step:i () in
        let batch = if i = 1 then first else train (i - 1) in
        let ~state:next, ~loss = update !state batch corrections in
        state := next;
        Exn.protect
          ~finally:(fun () -> Fox_jit.release loss)
          ~f:(fun () ->
            if i = 1 || i = steps || i % Int.max 1 (steps / 5) = 0
            then (
              let loss = Value.to_float_exn loss in
              if not (Float.is_finite loss)
              then raise_s [%message "Non-finite training loss" (i : int)];
              print_s [%message "" ~step:(i : int) (loss : float)]))
      done;
      let train_batch = measure first in
      let held_out = measure validation in
      print_s [%message "Final" (train_batch : metrics) (held_out : metrics)];
      if check
         && not Float.(held_out.loss < 0.5 * before.loss && held_out.accuracy >= 0.75)
      then
        raise_s
          [%message
            "Expected learning on held-out examples"
              (before : metrics)
              (held_out : metrics)])
;;

let run (Task (toy, dataset)) ~client ~steps ~check =
  let task =
    match check with
    | true -> toy
    | false -> dataset ()
  in
  train_model ~client ~steps ~check task
;;
