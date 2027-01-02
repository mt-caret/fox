open! Core
open! Fox_core

(** Form the two overlapping views after transferring a single token window. *)
val%fox tokens
  :  (Value.t[@shape [ batch; window ]])
  -> ids:(Value.t[@shape [ batch; window - 1 ]])
     * targets:(Value.t[@shape [ batch; window - 1 ]])
