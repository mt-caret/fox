(** CloverLM with grouped-query attention, normalized residual branches and a tied
    embedding and output matrix. *)

open! Core
open! Ox
open! Fox_core

module Config : sig
  type t =
    { context : int
    ; vocabulary : int
    ; layers : int
    ; heads : int
    ; kv_heads : int
    ; depth : int
    }
  [@@deriving sexp_of]

  val tiny : t

  (** One block with projection dimensions divisible by 128. *)
  val probe : t

  (** The full layer count, head depth and context, at width 512. *)
  val scaled : t

  (** The published 29-block model. *)
  val reference : t

  val width : t -> int
  val parameters : t -> int
end

(** Each of the six block projections gets a distinct scalar Int64 key. Inputs, weights
    and outputs here are Bfloat16. The tied vocabulary projection always uses ordinary
    matrix multiplication. *)
module type Projection = sig
  val%fox linear
    :  key:(Value.t[@shape []])
    -> weight:(Value.t[@shape [ output; input ]])
    -> (Value.t[@shape [ tokens; input ]])
    -> (Value.t[@shape [ tokens; output ]])
end

module Precision : sig
  type t =
    | Float32
    | Bfloat16
    | Custom of (module Projection)
end

module Execution : sig
  type t =
    { precision : Precision.t
    ; fused_attention : bool
    ; checkpoint : bool
    }

  val float32 : t
end

type t [@@deriving fox]

(** Float32 parameters. Weight matrices have standard deviation 0.02, RMS gains start at
    one and each learned attention scale starts at the square root of the head depth. *)
val create : config:Config.t -> seed:int -> t

(** Initialize from a runtime Int64 key inside [jit] or [pmap]. Every matrix gets a
    separate random stream. With [scan:true], initialize the stacked fields one layer at a
    time with the same keys as the unrolled model. The distributions match [create], but
    the draws differ. *)
val%fox create_from_key
  :  config:(Config.t[@static])
  -> scan:(bool[@static])
  -> (Value.t[@shape []])
  -> (t[@fox.spec initial_spec config])

(** Stack each field of the host block parameters once. The resulting model runs the same
    layers with [Fox.Control.scan] and keeps this layout in the optimizer. *)
val stack : t -> t

(** Pass a fresh scalar Int64 [key] for each microbatch. The built-in precisions are
    deterministic. Both return Float32 logits. Fused grouped attention uses CUDA and
    Bfloat16 with a head depth divisible by eight up to 128. Its pullback requires at
    least two time steps. *)
val%fox forward
  :  config:(Config.t[@static])
  -> execution:(Execution.t[@static])
  -> key:(Value.t[@shape []])
  -> t
  -> (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time; vocabulary ]])

module For_testing : sig
  (** Also return the mean squared hidden activations across the layers, weighted at every
      step by the shared final RMS gain. *)
  val%fox with_readout
    :  config:(Config.t[@static])
    -> execution:(Execution.t[@static])
    -> key:(Value.t[@shape []])
    -> t
    -> (Value.t[@shape [ batch; time ]])
    -> logits:(Value.t[@shape [ batch; time; vocabulary ]])
       * auxiliary:(Value.t[@shape []])
end
