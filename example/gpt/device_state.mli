open! Core
open! Fox_core

(** Upload all leaves and wait for them before returning. Release any new device buffers
    if an upload, wait or reconstruction fails. *)
val upload : (module Treeable.S with type t = 'a) -> client:Openxla.Client.t -> 'a -> 'a
