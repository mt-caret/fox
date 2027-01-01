open! Core
open! Ox
open! Fox_core

type t [@@deriving fox]

module Cache : sig
  type t [@@deriving fox]
end

(** Require exactly the named Float32 Llama tensors expected by [config]. *)
val of_tensors_exn : Config.t -> Tensor.t String.Map.t -> t

(** Load [config.json] and [model.safetensors] from a local directory. *)
val load : string -> (Config.t * t) Or_error.t

(** Full causal forward pass over one or more tokens. Returns next-token logits for every
    position and a complete prefix for [decode]. *)
val%fox prefill
  :  config:(Config.t[@static])
  -> t
  -> (Value.t[@shape [ batch; steps ]])
  -> logits:(Value.t[@shape [ batch; steps; vocabulary ]]) * cache:Cache.t

(** Append one token in each row. Requires space in the cache. *)
val%fox decode
  :  config:(Config.t[@static])
  -> t
  -> Cache.t
  -> (Value.t[@shape [ batch; 1 ]])
  -> logits:(Value.t[@shape [ batch; 1; vocabulary ]]) * cache:Cache.t
