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

(** Rotate Float32 rows on the final axis. The penultimate axis is time. For multi-head
    inputs, use [[batch; heads; time; depth]] and transpose back before attention. With
    [`Interleaved], pair [i] uses features [2*i] and [2*i + 1]. With [`Split_half], it
    uses [i] and [i + pairs]. *)
val%fox apply
  :  layout:([ `Interleaved | `Split_half ][@static])
  -> t
  -> (Value.t[@shape prefix @ [ time; 2 * pairs ]])
  -> (Value.t[@shape prefix @ [ time; 2 * pairs ]])

(** CUDA jit only. Apply unit-gain RMS normalization and split-half rotary embeddings to
    packed Bfloat16 queries and keys. Multiply just the queries by [query_scale] after
    rotation. Compute in Float32 and round once back to Bfloat16. Values pass through
    unchanged. The fixed tables must have shape [[time, depth / 2]]. Depth must be a power
    of two from 8 through 256. [eps] and [query_scale] must be finite in Float32, with
    positive [eps]. First derivatives are supported with respect to the packed projection
    only. *)
val%fox fused_qkv
  :  eps:(float[@static])
  -> query_scale:(float[@static])
  -> (t[@static])
  -> (Value.t[@shape [ batch; time; 3; heads; depth ]])
  -> (Value.t[@shape [ batch; time; 3; heads; depth ]])

(** Like [apply], with a runtime Int64 vector of row indices into the table. The same
    positions apply to all leading axes. A position [p] in a table created with [offset]
    rotates by the phase for [p + offset]. Use a length-one vector to advance a decoder
    without specializing its JIT on the position. *)
val%fox apply_at
  :  layout:([ `Interleaved | `Split_half ][@static])
  -> t
  -> positions:(Value.t[@shape [ steps ]])
  -> (Value.t[@shape prefix @ [ steps; 2 * pairs ]])
  -> (Value.t[@shape prefix @ [ steps; 2 * pairs ]])
