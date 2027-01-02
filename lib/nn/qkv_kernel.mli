open! Core
open! Ox_kernel
open! Fox_core

module Config : sig
  type t =
    { eps : float
    ; query_scale : float
    }
end

val forward : Config.t Primitive.declaration
val describe : Primitive.t -> [ `Forward | `Tangent | `Backward ] option
