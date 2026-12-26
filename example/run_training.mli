(** Train all parameters with Adam, keeping parameters and moments on the device. *)

open! Core
open! Fox_core
open! Fox_models

type t =
  | Task :
      (module Treeable.S with type t = 'a) * 'a Training.t * (unit -> 'a Training.t)
      -> t

val run : t -> client:Openxla.Client.t -> steps:int option -> check:bool -> unit
