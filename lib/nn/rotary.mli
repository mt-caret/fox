open! Core
open! Fox_core

(** A pair of Float32 sine and cosine tables. Reuse one pair across heads, layers, queries
    and keys with the same positions and head depth. *)
type t [@@deriving fox]

(** Row [p] represents position [p + offset]. Pair [i] rotates by
    [(p + offset) / theta ** (2*i / depth)] radians. [depth] must be positive and even.
    [theta] defaults to 10,000 and [offset] defaults to zero. *)
val create : ?theta:float -> ?offset:int -> time:int -> depth:int -> unit -> t

(** Rotate Float32 rows on the final axis. The penultimate axis is time. For multi-head
    inputs, use [[batch; heads; time; depth]] and transpose back before attention. With
    [`Interleaved], pair [i] uses features [2*i] and [2*i + 1]. With [`Split_half], it
    uses [i] and [i + pairs]. *)
val%fox apply
  :  layout:([ `Interleaved | `Split_half ][@static])
  -> t
  -> (Value.t[@shape prefix @ [ time; 2 * pairs ]])
  -> (Value.t[@shape prefix @ [ time; 2 * pairs ]])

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
