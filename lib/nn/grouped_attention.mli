open! Core
open! Fox

(** [starts] marks packed document boundaries. The capacity of [batch * slots_per_row]
    documents is shared across all rows. *)
val apply
  :  window:int option
  -> documents:(starts:Value.t * slots_per_row:int) option
  -> query:Value.t
  -> key:Value.t
  -> value:Value.t
  -> Value.t

val describe
  :  Primitive.t
  -> [ `Forward | `Backward of [ `Query | `Key | `Value ] ] option
