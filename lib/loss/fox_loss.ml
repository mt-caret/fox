open! Core
open! Fox_core

let%fox cross_entropy
  ~(targets : (Value.t[@shape rows @ [ classes ]]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let log_probabilities = Value.log_softmax logits ~dim:(-1) in
  let open Value.O in
  -Value.sum (targets * log_probabilities) / Value.sum targets
;;

let%fox binary_cross_entropy
  ~(targets : (Value.t[@shape dims]))
  (logits : (Value.t[@shape dims]))
  : (Value.t[@shape []])
  =
  let constant x =
    Value.scalar_like logits x |> Value.broadcast ~dims:(Value.dims logits)
  in
  (* At zero [maximum] splits its tangent equally. [abs] consequently has zero derivative
     there and the derivative of the entire loss is [0.5 - target]. *)
  let positive = Value.maximum logits (constant 0.) in
  let abs = Value.maximum logits (Value.neg logits) in
  let open Value.O in
  Value.mean (positive - (targets * logits) + Value.log (constant 1. + Value.exp (-abs)))
;;

let%fox mse ~(targets : (Value.t[@shape dims])) (predictions : (Value.t[@shape dims]))
  : (Value.t[@shape []])
  =
  let error = Value.sub predictions targets in
  Value.mean (Value.mul error error)
;;

module Sparse = Sparse
