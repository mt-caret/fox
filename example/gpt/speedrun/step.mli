(** One data-parallel update. Accumulate per-replica gradients before reducing them so
    that the optimizer communicates once per update. *)

open! Core
open! Ox
open! Fox_core

(** Select the training vocabulary on the host. The first stage starts at update one.
    Check every stage against [schedule_steps] even for a shorter prefix run. *)
module Candidate_schedule : sig
  type stage
  type t

  (** Parse [STEP,CLASSES] or [STEP,full]. Each start is inclusive. *)
  val stage_of_string : string -> stage

  val create
    :  vocabulary:int
    -> schedule_steps:int
    -> sampled_classes:int option
    -> sampled_updates:int option
    -> stages:stage list
    -> t

  (** [None] uses the full classifier without sampling. *)
  val classes : t -> step:int -> int option
end

module Schedule : sig
  type t [@@deriving fox]

  (** Keep the full rate for 30% of the run, then decay linearly. [step] starts at 1.
      Multiply the resulting rate by [rate_scale]. [longer_head_memory] doubles the
      half-life of the classifier's second moment. Keep this choice fixed throughout
      training. [head_rate] overrides the output token table's peak rate. The copy gate,
      sparse rows and independent input embedding keep their own rates. *)
  val create
    :  step:int
    -> steps:int
    -> rate_scale:float
    -> longer_head_memory:bool
    -> head_rate:float option
    -> t
end

(** Both NorMuon variants use the same rates. Choose the matrix orthogonalization
    independently of the AdamW hyperparameters for the remaining leaves. *)
type optimizer =
  | Muon
  | Normuon of Fox_optim.Muon.orthogonalization

module State : sig
  type t [@@deriving fox]

  val leaves : t -> Value.t list
  val params : t -> Model.t

  (** With [lagged], calibrate each squared ReLU separately on each replica. With [tied],
      initialize the output table from the input embeddings at one two-hundredth of their
      scale. *)
  val%fox create
    :  optimizer:(optimizer[@static])
    -> lagged:(bool[@static])
    -> tied:(bool[@static])
    -> Model.t
    -> t
end

val%fox evaluate
  :  config:(Model.Config.t[@static])
  -> Model.t
  -> (Value.t[@shape [ batch; window ]])
  -> (Value.t[@shape []])

val%fox evaluate_memory
  :  config:(Model.Config.t[@static])
  -> Model.t
  -> (Value.t[@shape [ batch; window ]])
  -> (Value.t[@shape [ 1; batch; window - 1; memory_width ]])
  -> (Value.t[@shape []])

(** Compare predictors on the same Float32 logits. With [overlap], report the mean
    negative log probability of each half row separately. Only the mixture uses suffix
    frequencies. *)
val%fox evaluate_details
  :  config:(Model.Config.t[@static])
  -> overlap:(bool[@static])
  -> Model.t
  -> (Value.t[@shape [ batch; window ]])
  -> (Suffix.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Suffix))])
  -> model:(Value.t[@shape []])
     * mixture:(Value.t option[@fox.spec Fox.Spec.option (Fox.Spec.tensor [])])
     * halves:(Value.t option
              [@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Var "batch"; Const 2 ])])

module Embedding : sig
  type t =
    { value :
        (Value.t option
        [@fox.spec
          Fox.Spec.option
            (Fox.Spec.tensor [ Var "batch"; Var "time"; Var "memory_width" ])])
    }
  [@@deriving fox]
end

module Batch : sig
  type t [@@deriving fox]

  val with_embedding : t -> Value.t -> t

  (** Prepare [count; batch; time + 1] windows for a scan. When [classes] is supplied,
      draw a separate set for each of [groups] contiguous pieces per slice and replica.
      [groups] must divide the local batch. [first_microbatch] counts from 1 across all
      updates. Prediction weights depend on the optimizer update [step]. *)
  val stack
    :  sampling:Gpt.Candidate_set.sampling
    -> seed:int
    -> step:int
    -> copy_head:bool
    -> mtp_schedule_steps:int option
    -> vocabulary:int
    -> classes:int option
    -> groups:int
    -> replica:int
    -> replicas:int
    -> first_microbatch:int
    -> Tensor.t
    -> t
end

(** Add one of [count] equally sized microbatches. Each window has one more token than the
    number of next-token predictions. *)
val%fox accumulate
  :  config:(Model.Config.t[@static])
  -> count:(int[@static])
  -> carry:State.t
  -> input:Batch.t
  -> carry:State.t * output:Embedding.t

(** Average gradients across replicas, update the projection banks and auxiliary
    parameters, then clear the accumulators. Use the optimizer passed to [State.create].
    [momentum] sets the decay of the gradient history for the hidden matrices.
    [record_rates] selects the NorMuon record's AdamW rates and disables auxiliary decay.
    [tied] combines the embedding and head gradients into one projection update. It may
    switch from true to false once. Pass the initial setting to [State.create]. *)
val%fox finish
  :  momentum:(float[@static])
  -> optimizer:(optimizer[@static])
  -> record_rates:(bool[@static])
  -> tied:(bool[@static])
  -> State.t
  -> Schedule.t
  -> state:State.t * loss:(Value.t[@shape []])
