open! Core
open! Fox_core
open! Nano_model

module Preset : sig
  type t =
    | Shakespeare
    | Gpt2
  [@@deriving sexp_of]

  val steps : t -> int
end

module State : sig
  include Treeable.S

  val params : t -> Network.t

  (** Place a full host state once per local replica, optionally splitting the moments. *)
  val upload : client:Openxla.Client.t -> shard_optimizer:bool -> t -> t iarray

  (** All workers participate. Only process zero receives the full state. *)
  val for_checkpoint
    :  client:Openxla.Client.t
    -> shard_optimizer:bool
    -> t iarray
    -> t option
end

val init : Network.t -> State.t

(** Check the same fixed list of settings on every worker before any model collective.
    Single-process jobs skip the check. *)
val check_worker_settings : client:Openxla.Client.t -> (string * int64) iarray -> unit

val%fox objective
  :  config:(Network.Config.t[@static])
  -> bf16:(bool[@static])
  -> ?key:(Value.t[@shape []])
  -> Network.t
  -> (Value.t[@shape [ batch; window ]])
  -> (Value.t[@shape []])

(** Evaluate without dropout. [batch] supplies one shard for each local replica, indexed
    by its global number. The result is the mean loss across all replicas. Use
    [~check_indices:false] only if the sampler validates every token against the
    configured vocabulary.

    Keep the host windows returned by [batch] unchanged until the evaluation call returns.
    Fox may request several windows before copying the first one. You can reuse the
    storage on the next call without waiting for the device. *)
val make_evaluate
  :  client:Openxla.Client.t
  -> config:Network.Config.t
  -> bf16:bool
  -> check_indices:bool
  -> State.t iarray
  -> batch:(replica:int -> Value.t)
  -> Value.t

(** A single microbatch per update. Pass the host windows at submission time so a
    streaming reader can supply an already prepared batch. [step] starts at one. This
    consumes the old device states and returns a device loss. As in [with_update], keep
    the windows unchanged until the call returns. *)
val make_update
  :  ?shard_optimizer:bool
  -> ?transfers:Fox_jit.Transfers.t
  -> ?check_indices:bool
  -> preset:Preset.t
  -> client:Openxla.Client.t
  -> config:Network.Config.t
  -> bf16:bool
  -> seed:int
  -> unit
  -> State.t iarray
  -> step:int
  -> batch:(replica:int -> Value.t)
  -> state:State.t iarray * loss:Value.t

(** Compile a training step for a device-resident copy of [initial] per local device. Each
    update consumes the old states, returning their replacements and one global mean loss.
    [batch] draws a host window tensor per replica per microbatch. With several
    microbatches, stack the windows for one device loop before synchronizing gradients.
    Replica numbers are global and start at zero. Use the supplied step and replica
    numbers to select windows independently of callback order. Updates and microbatches
    count from one across the run. Both must fit in [int]. Invalid steps are rejected
    before sampling. Once the device loop starts, a failed update can still consume its
    input weights, including when an index check fails.

    Keep every window from [batch] unchanged until [update] returns, as in
    [make_evaluate]. This covers all replicas and microbatches of one update.

    Run all updates inside [f] so the gradient buffers can be released promptly.
    [shard_optimizer] defaults to false and must match [State.upload] and
    [State.for_checkpoint]. [check_indices] defaults to true and has the same precondition
    as in [make_evaluate]. *)
val with_update
  :  ?shard_optimizer:bool
  -> ?transfers:Fox_jit.Transfers.t
  -> ?check_indices:bool
  -> preset:Preset.t
  -> client:Openxla.Client.t
  -> config:Network.Config.t
  -> bf16:bool
  -> microbatches:int
  -> seed:int
  -> batch:(step:int -> replica:int -> Value.t)
  -> initial:State.t iarray
  -> f:(update:(State.t iarray -> step:int -> state:State.t iarray * loss:Value.t) -> 'a)
  -> unit
  -> 'a

(** Queue [count] complete optimizer updates in one program. Each step uses one
    microbatch. Keep every window from [batch] unchanged across all [count] steps until
    the call returns, as in [make_evaluate]. Disable index checks only when the sampler
    validates every token. *)
val make_updates
  :  ?transfers:Fox_jit.Transfers.t
  -> ?check_indices:bool
  -> shard_optimizer:bool
  -> preset:Preset.t
  -> client:Openxla.Client.t
  -> config:Network.Config.t
  -> bf16:bool
  -> seed:int
  -> batch:(step:int -> replica:int -> Value.t)
  -> unit
  -> State.t iarray
  -> first_step:int
  -> count:int
  -> state:State.t iarray * loss:Value.t
