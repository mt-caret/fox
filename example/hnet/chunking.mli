(** One level of H-Net dynamic chunking (Hwang, Wang and Gu, sections 2.2–2.3). Each row
    is an independent, unpadded sequence of bytes. *)

open! Core
open! Ox
open! Fox_core

module Router : sig
  type t [@@deriving fox]

  (** Two independent trainable projections, both initialized to the identity. *)
  val create : width:int -> t

  (** Compare each encoder output with its predecessor. Byte zero always starts a chunk. *)
  val%fox probabilities
    :  t
    -> (Value.t[@shape [ batch; bytes; width ]])
    -> (Value.t[@shape [ batch; bytes ]])
end

(** A strict majority starts a new chunk. Ties extend the current one. *)
val%fox boundaries
  :  (Value.t[@shape [ batch; bytes ]])
  -> (Value.t[@shape [ batch; bytes ]])

(** Maximum number of chunks in any row, as an Int64 scalar. *)
val%fox required_slots : (Value.t[@shape [ batch; bytes ]]) -> (Value.t[@shape []])

(** [target] is the desired number of bytes per chunk. The discrete boundary rate is held
    fixed while differentiating through the mean probability. *)
val%fox ratio_loss
  :  target:(float[@static])
  -> boundaries:(Value.t[@shape [ batch; bytes ]])
  -> (Value.t[@shape [ batch; bytes ]])
  -> (Value.t[@shape []])

type t [@@deriving fox]

(** Keep the encoder output at each boundary in order. [slots] must cover every row, e.g.
    use the byte length or a bucket chosen with [required_slots]. Run only causal layers
    over the result. Extra slots at the end of a row are discarded by [expand]. *)
val%fox compact
  :  slots:(int[@static])
  -> boundaries:(Value.t[@shape [ batch; bytes ]])
  -> probabilities:(Value.t[@shape [ batch; bytes ]])
  -> (Value.t[@shape [ batch; bytes; width ]])
  -> routing:t * chunks:(Value.t[@shape [ batch; slots; width ]])

(** Smooth the main network's outputs, repeat each until the next boundary, and pass
    gradients through the confidence in each decision. *)
val%fox expand
  :  t
  -> (Value.t[@shape [ batch; slots; width ]])
  -> (Value.t[@shape [ batch; bytes; width ]])
