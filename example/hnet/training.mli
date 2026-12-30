(** End-to-end next-byte training. Each row contains the context and one extra byte. *)

open! Core
open! Ox
open! Fox_core

module Metrics : sig
  type t =
    { nats : Value.t [@shape []]
    ; ratio : Value.t [@shape []]
    ; fraction : Value.t [@shape []]
    }
  [@@deriving fox]
end

module State : sig
  type t [@@deriving fox]

  val create : Network.t -> t
  val weights : t -> Network.t

  (** Running sums of training metrics, in Float64. Their lifetime follows the state. *)
  val totals : t -> Metrics.t
end

module Schedule : sig
  type t [@@deriving fox]

  (** [step] starts at one. Learning rates and bias corrections are runtime scalars. *)
  val create : step:int -> learning_rate:float -> t
end

(** Plans read only input bytes. In particular, the extra target at the end of each row
    cannot affect the number or placement of boundaries. *)
val%fox plan
  :  config:(Network.Config.t[@static])
  -> Network.Outer.t
  -> (Value.t[@shape [ batch; length ]])
  -> boundaries:(Value.t[@shape [ batch; length - 1 ]]) * required:(Value.t[@shape []])

val%fox evaluate
  :  config:(Network.Config.t[@static])
  -> Network.t
  -> (Value.t[@shape [ batch; length ]])
  -> Metrics.t

(** Differentiate cross-entropy plus [0.03 * ratio], clip globally, and update both
    parameter groups with AdamW. The outer learning rate follows Appendix C. *)
val%fox step
  :  config:(Network.Config.t[@static])
  -> slots:(int[@static])
  -> ?boundaries:(Value.t[@shape [ batch; length - 1 ]])
  -> State.t
  -> Schedule.t
  -> (Value.t[@shape [ batch; length ]])
  -> state:State.t * metrics:Metrics.t
