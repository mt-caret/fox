(** A mixed optimizer for nanoGPT. Only the hidden projections use Muon. The tied token
    embedding, positions and normalization gains retain AdamW. *)

open! Core
open! Fox_core
open! Nano_model

type t [@@deriving fox]

val init : Network.t -> t
val params : t -> Network.t
val with_params : t -> params:Network.t -> t

module Make (_ : Fox_optim.Betas) : sig
  val%fox update
    :  matrix_rate:(Value.t[@shape []])
    -> learning_rate:(Value.t[@shape []])
    -> corrections:
         (first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    -> gradients:Network.t
    -> t
    -> t
end
