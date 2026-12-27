open! Core

(** Run the comparison if this build includes the Torch backend. *)
val run : check:(string -> 'a -> unit) -> f:(unit -> 'a) -> unit
