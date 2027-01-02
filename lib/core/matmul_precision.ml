open! Core

type t =
  [ `Default
  | `High
  | `Highest
  ]
[@@deriving compare, equal, hash, sexp, enumerate]
