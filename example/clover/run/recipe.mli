(** Reference training schedule and smaller presets for testing the same implementation. *)

open! Core
open! Ox

module Preset : sig
  type t =
    | Tiny
    | Probe
    | Scaled
    | Reference
  [@@deriving enumerate, sexp]
end

type t = private
  { config : Clover_model.Config.t
  ; batch_size : int
  ; micro_batch_size : int
  ; updates : int
  ; warmup : int
  ; cooldown : int
  ; validate_every : int
  ; save_every : int
  }
[@@deriving sexp_of]

(** [batch_size] counts sequences across all replicas and all microbatches in one
    optimizer update. [climbmix] selects the 32,000-token vocabulary even for [Tiny]. *)
val create : ?batch_size:int -> ?micro_batch_size:int -> ?climbmix:bool -> Preset.t -> t

val tokens_per_update : t -> int
val accumulation : t -> replicas:int -> int

(** Learning rate used by update [step], numbered from one. Stopping early never shortens
    the warmup or brings forward the cooldown. *)
val learning_rate : t -> step:int -> float
