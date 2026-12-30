open! Core
open! Ox
open! Fox_core
module Matrices = Model.Matrices
module Auxiliary = Model.Auxiliary

module Adam =
  Fox_optim.Make_with_betas
    (Value)
    (struct
      let beta1 = 0.8
      let beta2 = 0.95
    end)

module Schedule = struct
  type t =
    { rate : Value.t [@shape []]
    ; correction1 : Value.t [@shape []]
    ; correction2 : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ~step ~steps =
    let progress = Float.of_int (step - 1) /. Float.of_int steps in
    let eta = Float.min 1. ((1. -. progress) /. 0.7) in
    let rate = Value.of_float ~type_:Float32 eta in
    let ~first_moment:correction1, ~second_moment:correction2 =
      Adam.corrections ~type_:Float32 ~step ()
    in
    { rate; correction1; correction2 }
  ;;
end

module State = struct
  type t =
    { params : Model.t
    ; velocity : Matrices.t
    ; first : Auxiliary.t
    ; second : Auxiliary.t
    ; moment :
        (Ngram.Moment.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tree (module Ngram.Moment))])
    ; gradients : Model.t
    ; loss : Value.t [@shape []]
    }
  [@@deriving fox]

  let leaves x = tree_of_t x |> Value_tree.flatten
  let params t = t.params

  let%fox empty (params : Model.t) : Model.t =
    let zero = Value.of_float ~type_:Float32 0. in
    Model.tree_of_t params
    |> Value_tree.map ~f:(fun p -> Value.broadcast zero ~dims:(Value.dims p))
    |> Model.t_of_tree
  ;;

  let%fox create (params : Model.t) : t =
    let zeros = (empty [@fox]) params in
    let loss = Value.of_float ~type_:Float32 0. in
    { params
    ; velocity = zeros.matrices
    ; first = zeros.auxiliary
    ; second = zeros.auxiliary
    ; moment = Option.map params.memory ~f:(Ngram.Moment.zeros [@fox])
    ; gradients = zeros
    ; loss
    }
  ;;
end

let%fox evaluate
  ~(config : (Model.Config.t[@static]))
  (params : Model.t)
  ({ windows; hashes } : Ngram.Batch.t)
  : (Value.t[@shape []])
  =
  let ~ids:inputs, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
  (Model.loss ~config [@fox]) ?hashes params ~inputs ~targets
;;

let%fox accumulate
  ~(config : (Model.Config.t[@static]))
  ~(count : (int[@static]))
  ~(carry : State.t)
  ~(input : Ngram.Batch.t)
  : carry:State.t * output:unit
  =
  let%fox objective (params : Model.t) : (Value.t[@shape []]) =
    (evaluate ~config [@fox]) params input
    |> fun x -> Value.scale x (1. /. Float.of_int count)
  in
  let ~value, ~gradient = (Fox.grad_and_value objective [@fox]) carry.params in
  let tree = Model.tree_of_t gradient in
  let gradients =
    List.map2_exn
      (Value_tree.flatten (Model.tree_of_t carry.gradients))
      (Value_tree.flatten tree)
      ~f:Value.add
    |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
    |> Model.t_of_tree
  in
  ~carry:{ carry with gradients; loss = Value.add carry.loss value }, ~output:()
;;

let%fox matrices
  ~(rate : (Value.t[@shape []]))
  ~(params : Matrices.t)
  ~(velocity : Matrices.t)
  ~(gradients : Matrices.t)
  : params:Matrices.t * velocity:Matrices.t
  =
  let step = Fox_optim.Muon.update ~momentum:0.95 ~weight_decay:0.05 [@fox] in
  let learning_rate = Value.scale rate 0.025 in
  let update get =
    step
      ~weights:(get params)
      ~velocity:(get velocity)
      ~gradients:(get gradients)
      ~learning_rate
  in
  let ~weights:attention, ~velocity:attention_v = update (fun t -> t.attention) in
  let ~weights:up, ~velocity:up_v = update (fun t -> t.up) in
  let ~weights:down, ~velocity:down_v = update (fun t -> t.down) in
  ( ~params:{ attention; up; down }
  , ~velocity:{ attention = attention_v; up = up_v; down = down_v } )
;;

let%fox auxiliary
  ~(schedule : Schedule.t)
  ~(params : Auxiliary.t)
  ~(first : Auxiliary.t)
  ~(second : Auxiliary.t)
  ~(gradients : Auxiliary.t)
  : params:Auxiliary.t * first:Auxiliary.t * second:Auxiliary.t
  =
  let step = Adam.adamw ~weight_decay:0.001 ~eps:1e-10 () [@fox] in
  let update ~peak get =
    let learning_rate = Value.scale schedule.rate peak in
    let corrections =
      ~first_moment:schedule.correction1, ~second_moment:schedule.correction2
    in
    step
      ~learning_rate
      ~corrections
      ~gradients:(get gradients)
      (~params:(get params), ~first_moment:(get first), ~second_moment:(get second))
  in
  let ~params:embedding, ~first_moment:em, ~second_moment:ev =
    update ~peak:0.7 (fun t -> t.embedding)
  in
  let ~params:head, ~first_moment:hm, ~second_moment:hv =
    update ~peak:0.004 (fun t -> t.head)
  in
  let ~params:gains, ~first_moment:gm, ~second_moment:gv =
    update ~peak:0.015 (fun t -> t.gains)
  in
  ( ~params:{ embedding; head; gains }
  , ~first:{ embedding = em; head = hm; gains = gm }
  , ~second:{ embedding = ev; head = hv; gains = gv } )
;;

let%fox finish
  ~(config : (Model.Config.t[@static]))
  ({ params; velocity; first; second; moment; gradients; loss } : State.t)
  (schedule : Schedule.t)
  : state:State.t * loss:(Value.t[@shape []])
  =
  let gradients =
    Model.tree_of_t gradients |> Value_tree.map ~f:Fox.Parallel.pmean |> Model.t_of_tree
  in
  let ~params:matrices, ~velocity =
    (matrices [@fox])
      ~rate:schedule.rate
      ~params:params.matrices
      ~velocity
      ~gradients:gradients.matrices
  in
  let ~params:auxiliary, ~first, ~second =
    (auxiliary [@fox])
      ~schedule
      ~params:params.auxiliary
      ~first
      ~second
      ~gradients:gradients.auxiliary
  in
  let memory, moment =
    match config.ngram, params.memory, gradients.memory, moment with
    | None, None, None, None -> None, None
    | ( Some { peak; channels = _; rows_per_channel = _; signs = _ }
      , Some memory
      , Some gradients
      , Some moment ) ->
      let ~table, ~moment =
        (Ngram.update ~peak [@fox])
          ~rate:schedule.rate
          ~correction:schedule.correction2
          ~gradients
          memory
          moment
      in
      Some table, Some moment
    | _ -> invalid_arg "Ngram: inconsistent optimizer state"
  in
  let params = { Model.matrices; auxiliary; memory } in
  let gradients = (State.empty [@fox]) params in
  let state =
    { State.params
    ; velocity
    ; first
    ; second
    ; moment
    ; gradients
    ; loss = Value.of_float ~type_:Float32 0.
    }
  in
  ~state, ~loss:(Fox.Parallel.pmean loss)
;;
