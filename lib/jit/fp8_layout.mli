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

(** [run] writes two complete matrices of bytes and a partial sum per channel for each
    group of [tile_rows] tokens. *)
val layouts
  :  tokens:int
  -> channels:int
  -> tile_rows:int
  -> run:(results:Shape.t iarray -> Op.t iarray)
  -> t

val check_scale : Op.t -> unit
val supports_squared_relu : tokens:int -> channels:int -> bool

(** [bounded] applies the mask from the fixed-scale contraction before the squared ReLU
    pullback. *)
val squared_relu : bounded:bool -> pre:Op.t -> cotangent:Op.t -> scale:Op.t -> t
