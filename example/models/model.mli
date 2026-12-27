(** A small inference example with a fixed input and independently computed logits. *)

open! Core
open! Fox_core

module Indexed : sig
  type t = features:Value.t * indices:Value.t
end

type 'a t =
  { summary : string
  ; input : 'a
  ; forward : ('a -> Value.t) Fox.Fn.t
  ; expected : Tensor.t
  }
