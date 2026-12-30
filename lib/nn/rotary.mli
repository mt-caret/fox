open! Core
open! Ox_kernel
open! Fox_core

(** A pair of Float32 sine and cosine tables. Reuse one pair across heads, layers, queries
    and keys with the same positions and head depth. *)
type t [@@deriving fox]

(** Row [p] represents position [p + offset]. Pair [i] rotates by
    [(p + offset) / theta ** (2*i / depth)] radians. [depth] must be positive and even.
    [theta] defaults to 10,000 and [offset] defaults to zero. *)
val create : ?theta:float -> ?offset:int -> time:int -> depth:int -> unit -> t

(** Set the signed rotation in radians per token for each pair of features. Use zero for
    pairs that should pass through unchanged. The head depth is twice the number of
    frequencies. As with [create], position zero is at [offset] (default zero). *)
val of_frequencies : ?offset:int -> time:int -> float32 iarray -> t

(** Rotate Float32 rows on the final axis. With [`Interleaved], pair [i] uses features
    [2*i] and [2*i + 1]. With [`Split_half], it uses [i] and [i + pairs]. *)
val%fox apply
  :  layout:([ `Interleaved | `Split_half ][@static])
  -> t
  -> (Value.t[@shape prefix @ [ time; 2 * pairs ]])
  -> (Value.t[@shape prefix @ [ time; 2 * pairs ]])
