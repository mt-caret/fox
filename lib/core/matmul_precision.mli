(** Operand precision requested from XLA for both sides of a matrix product. [`Default]
    lets the backend choose and can allow TF32 on supported GPUs. [`High] requests
    increased precision and [`Highest] the highest available. The exact algorithms depend
    on the device. On NVIDIA GPUs [`High] can still use TF32 for Float32 operands. Use
    [`Highest] to request full Float32 precision. *)

open! Core

type t =
  [ `Default
  | `High
  | `Highest
  ]
[@@deriving compare, equal, hash, sexp, enumerate]
