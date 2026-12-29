open! Core
open! Fox_core
open! Nano_model

module Preset : sig
  type t =
    | Shakespeare
    | Gpt2
  [@@deriving sexp_of]

  val steps : t -> int
end

module State : sig
  include Treeable.S

  val params : t -> Network.t
end

val init : Network.t -> State.t

val%fox objective
  :  config:(Network.Config.t[@static])
  -> bf16:(bool[@static])
  -> ?key:(Value.t[@shape []])
  -> Network.t
  -> (Value.t[@shape [ batch; window ]])
  -> (Value.t[@shape []])

(** Compile a training step for a device-resident [initial] state. Each update consumes
    the old state, returning its replacement and a scalar mean loss. [batch] draws one
    fresh window tensor per microbatch, numbered from one across updates. Run all updates
    inside [f] so the gradient buffers can be released promptly. *)
val with_update
  :  ?transfers:Fox_jit.Transfers.t
  -> preset:Preset.t
  -> client:Openxla.Client.t
  -> config:Network.Config.t
  -> bf16:bool
  -> microbatches:int
  -> seed:int
  -> batch:(step:int -> Value.t)
  -> initial:State.t
  -> f:(update:(State.t -> step:int -> state:State.t * loss:Value.t) -> 'a)
  -> unit
  -> 'a
