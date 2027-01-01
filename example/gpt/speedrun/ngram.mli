(** Bounded, signed bigram and trigram embeddings. *)

open! Core
open! Ox
open! Fox_core

module Config : sig
  type t = private
    { rows_per_channel : int
    ; channels : int
    ; peak : float
    ; signs : Value.t
    }
  [@@deriving sexp_of]

  (** Reserve one row per order for positions without enough history. [channels] is the
      embedding width. Use a fixed seed for both training and evaluation. *)
  val create : rows_per_channel:int -> channels:int -> peak:float -> seed:int -> t
end

module Hashes : sig
  type t [@@deriving fox]
end

module Batch : sig
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; hashes :
        (Hashes.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Hashes))])
    }
  [@@deriving fox]

  (** Compute the row and sign indices from host Int64 input windows. Each window starts a
      fresh prefix. Exclude the last token, used only as a target. *)
  val create : config:Config.t option -> Value.t -> t

  (** Reshape consecutive microbatches into a scan input. *)
  val stack : t -> count:int -> t
end

module Table : sig
  type t = { weights : Value.t [@shape [ rows; channels ]] } [@@deriving fox]

  val create : Config.t -> t
end

module Moment : sig
  type t [@@deriving fox]

  val%fox zeros : Table.t -> t
end

(** Gather one signed vector per order and add the two. *)
val%fox read
  :  signs:(Value.t[@shape [ pool; channels ]])
  -> weights:(Value.t[@shape [ rows; channels ]])
  -> Hashes.t
  -> (Value.t[@shape [ batch; time; channels ]])

(** Scale each row by its bias-corrected running RMS. [rate] multiplies the peak learning
    rate. [correction] is the inverse bias factor for beta2 = 0.95. *)
val%fox update
  :  peak:(float[@static])
  -> rate:(Value.t[@shape []])
  -> correction:(Value.t[@shape []])
  -> gradients:Table.t
  -> Table.t
  -> Moment.t
  -> table:Table.t * moment:Moment.t
