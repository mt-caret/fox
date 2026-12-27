(** Operand precision requested from XLA for both sides of a matrix product. [`Default]
    lets the backend choose and can allow TF32 on supported GPUs. [`High] requests
    increased precision and [`Highest] the highest available. The exact algorithms depend
    on the device. *)

open! Core

type t =
  [ `Default
  | `High
  | `Highest
  ]
[@@deriving compare, equal, hash, sexp, enumerate]
