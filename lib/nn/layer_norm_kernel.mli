open! Core
open! Ox_kernel
open! Fox_core

module Config : sig
  type kind =
    | Layer
    | Rms

  type t =
    { kind : kind
    ; eps : float
    }
end

val forward : Config.t Primitive.declaration
