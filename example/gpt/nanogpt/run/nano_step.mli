open! Core
open! Fox_core
open! Nano_model

module State : sig
  include Treeable.S

  val params : t -> Network.t
end

val init : Network.t -> State.t

module Batch : sig
  type t [@@deriving fox]

  (** Compute the dropout key, learning rate and Adam bias corrections for the one-based
      update number [step]. *)
  val create : seed:int -> step:int -> windows:Value.t -> t
end

val%fox objective
  :  config:(Network.Config.t[@static])
  -> bf16:(bool[@static])
  -> ?key:(Value.t[@shape []])
  -> Network.t
  -> (Value.t[@shape [ batch; window ]])
  -> (Value.t[@shape []])

val%fox update
  :  config:(Network.Config.t[@static])
  -> bf16:(bool[@static])
  -> (State.t[@fox.spec state_spec])
  -> Batch.t
  -> state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
