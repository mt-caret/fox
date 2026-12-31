open! Core
open! Ox_kernel
open Openxla

(** Two decoded E4M3FN layouts of the scaled gradient and Float32 partial sums of the
    unscaled gradient. *)
type t =
  { by_token : Op.t
  ; by_channel : Op.t
  ; bias_sums : Op.t
  }

val supports_squared_relu : tokens:int -> channels:int -> bool

(** [bounded] applies the mask from the fixed-scale contraction before the squared ReLU
    pullback. *)
val squared_relu : bounded:bool -> pre:Op.t -> cotangent:Op.t -> scale:Op.t -> t
