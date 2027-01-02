open! Core
open! Ox
open! Fox_core

module Betas = struct
  let beta1 = 0.9
  let beta2 = 0.95
end

module Outer = Fox_optim.Make_with_betas (Network.Outer) (Betas)
module Inner = Fox_optim.Make_with_betas (Network.Inner) (Betas)
module Full = Fox_optim.Make (Network)

module Metrics = struct
  type t =
    { nats : Value.t [@shape []]
    ; ratio : Value.t [@shape []]
    ; fraction : Value.t [@shape []]
    }
  [@@deriving fox]

  let zero () =
    { nats = Value.of_float 0.; fraction = Value.of_float 0.; ratio = Value.of_float 0. }
  ;;

  (* Accumulate the same Float32 samples at the precision used by host reporting. *)
  let%fox accumulate ~(total : t) ~(sample : t) : t =
    let add ~sum ~sample = Value.add sum (Value.cast sample Float) in
    { nats = add ~sum:total.nats ~sample:sample.nats
    ; ratio = add ~sum:total.ratio ~sample:sample.ratio
    ; fraction = add ~sum:total.fraction ~sample:sample.fraction
    }
  ;;
end

module State = struct
  type t =
    { outer : (Outer.State.t[@fox.spec Fox.Spec.tree (module Outer.State)])
    ; inner : (Inner.State.t[@fox.spec Fox.Spec.tree (module Inner.State)])
    ; totals : Metrics.t
    }
  [@@deriving fox]

  let create ({ outer; inner } : Network.t) =
    { outer = Outer.init outer; inner = Inner.init inner; totals = Metrics.zero () }
  ;;

  let totals state = state.totals

  let weights { outer; inner; totals = _ } : Network.t =
    { outer = Outer.State.params outer; inner = Inner.State.params inner }
  ;;
end

module Schedule = struct
  type t =
    { learning_rate : Value.t [@shape []]
    ; first_moment : Value.t [@shape []]
    ; second_moment : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ~step ~learning_rate =
    let ~first_moment, ~second_moment = Inner.corrections ~type_:Float32 ~step () in
    { learning_rate = Value.of_float ~type_:Float32 learning_rate
    ; first_moment
    ; second_moment
    }
  ;;
end

let%fox inputs (window : (Value.t[@shape [ batch; length ]]))
  : (Value.t[@shape [ batch; length - 1 ]])
  =
  Value.slice window ~dim:1 ~start:0 ~stop:((Value.dims window).:(1) - 1)
;;

let%fox plan
  ~(config : (Network.Config.t[@static]))
  (outer : Network.Outer.t)
  (window : (Value.t[@shape [ batch; length ]]))
  : boundaries:(Value.t[@shape [ batch; length - 1 ]]) * required:(Value.t[@shape []])
  =
  (Network.plan ~config [@fox]) outer ((inputs [@fox]) window)
;;

let%fox measure
  ~(config : (Network.Config.t[@static]))
  ~(slots : (int[@static]))
  ?(boundaries : (Value.t[@shape [ batch; length - 1 ]]) option)
  (weights : Network.t)
  (window : (Value.t[@shape [ batch; length ]]))
  : Metrics.t
  =
  let targets = Value.slice window ~dim:1 ~start:1 ~stop:(Value.dims window).:(1) in
  let ~logits, ~ratio, ~fraction =
    (Network.forward ~config ~slots [@fox]) ?boundaries weights ((inputs [@fox]) window)
  in
  let nats = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
  { Metrics.nats; ratio; fraction }
;;

let%fox evaluate
  ~(config : (Network.Config.t[@static]))
  (weights : Network.t)
  (window : (Value.t[@shape [ batch; length ]]))
  : Metrics.t
  =
  let slots = (Value.dims window).:(1) - 1 in
  (measure ~config ~slots [@fox]) weights window
;;

let%fox step
  ~(config : (Network.Config.t[@static]))
  ~(slots : (int[@static]))
  ?(boundaries : (Value.t[@shape [ batch; length - 1 ]]) option)
  (state : State.t)
  ({ learning_rate; first_moment; second_moment } : Schedule.t)
  (window : (Value.t[@shape [ batch; length ]]))
  : state:State.t * metrics:Metrics.t
  =
  let%fox objective (weights : Network.t) : Metrics.t =
    (measure ~config ~slots [@fox]) ?boundaries weights window
  in
  (* One pullback differentiates the weighted sum and exposes the unregularized
     cross-entropy and actual boundary fraction without another forward pass. *)
  let cotangents : Metrics.t =
    { nats = Value.of_float32 1.s
    ; ratio = Value.of_float32 0.03s
    ; fraction = Value.of_float32 0.s
    }
  in
  let ~value:metrics, ~cotangent:gradient =
    (Fox.vjp objective [@fox]) (State.weights state) ~cotangents
  in
  let gradient = (Full.clip_by_global_norm ~max_norm:1. [@fox]) gradient in
  let corrections = ~first_moment, ~second_moment in
  let decay_if (shape : Shape.t) = Iarray.length shape.dims > 1 in
  let multiplier =
    match config.architecture with
    | Flat -> 1.
    | Hnet | Transformer_outer ->
      Float.sqrt
        (config.target *. Float.of_int config.width /. Float.of_int config.outer_width)
  in
  let outer =
    (Outer.adamw ~decay_if ~weight_decay:0.1 () [@fox])
      ~learning_rate:(Value.scale learning_rate multiplier)
      ~corrections
      ~gradients:gradient.outer
      state.outer
  in
  let inner =
    (Inner.adamw ~decay_if ~weight_decay:0.1 () [@fox])
      ~learning_rate
      ~corrections
      ~gradients:gradient.inner
      state.inner
  in
  let totals = (Metrics.accumulate [@fox]) ~total:state.totals ~sample:metrics in
  ~state:{ State.outer; inner; totals }, ~metrics
;;
