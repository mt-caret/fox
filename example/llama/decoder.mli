open! Core
open! Ox
open! Fox_core

(** Greedy generation for one prompt. Includes the first prediction from prefill and then
    advances the cache once per remaining token. *)
val generate
  :  ?client:Openxla.Client.t
  -> Config.t
  -> Model.t
  -> prompt:int list
  -> length:int
  -> int list

(** Return all Float32 logits under full and single-token cached computation. *)
val compare_logits
  :  ?client:Openxla.Client.t
  -> Config.t
  -> Model.t
  -> ids:int list
  -> full:Tensor.t * cached:Tensor.t
