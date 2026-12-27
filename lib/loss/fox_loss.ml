open! Core
open! Fox_core

let%fox cross_entropy
  ~(targets : (Value.t[@shape rows @ [ classes ]]))
  (logits : (Value.t[@shape rows @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let dims = `Just (Nonempty_list.singleton (-1)) in
  let expand = Value.broadcast ~dims:(Value.dims logits) in
  let open Value.O in
  let shifted = logits - expand (Value.max logits ~dims ~keep_dims:true) in
  let log_z = Value.log (Value.sum (Value.exp shifted) ~dims ~keep_dims:true) in
  Value.sum (targets * (expand log_z - shifted)) / Value.sum targets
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

let cross_entropy = (cross_entropy [@fox])
let binary_cross_entropy = (binary_cross_entropy [@fox])
let mse = (mse [@fox])

module Sparse = Sparse
