open! Core
open! Fox_core

let cross_entropy ~targets logits =
  let dims = `Just (Nonempty_list.singleton (-1)) in
  let expand = Value.broadcast ~dims:(Value.dims logits) in
  let open Value.O in
  let shifted = logits - expand (Value.max logits ~dims ~keep_dims:true) in
  let log_z = Value.log (Value.sum (Value.exp shifted) ~dims ~keep_dims:true) in
  Value.sum (targets * (expand log_z - shifted)) / Value.sum targets
;;

let binary_cross_entropy ~targets logits =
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

let mse ~targets predictions =
  let error = Value.sub predictions targets in
  Value.mean (Value.mul error error)
;;

module Sparse = Sparse
