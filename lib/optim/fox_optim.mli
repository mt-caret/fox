(** Optimizers on parameter trees. All leaves must use the same precision, Float or
    Float32. Cast to Bfloat16 only within the forward pass. Pass changing rates and
    corrections as scalar inputs to the JIT. *)

open! Core
open! Ox_kernel
open! Fox_core

module type Betas = sig
  val beta1 : float
  val beta2 : float
end

module Default_betas : Betas

(** Linear warmup over the first [warmup_steps] updates, then cosine decay. Steps start at
    zero. The final rate applies from [steps - 1] onwards. *)
val cosine_decay
  :  warmup_steps:int
  -> steps:int
  -> peak:float
  -> final:float
  -> step:int
  -> float

(** Configure both the updates and their bias corrections with one pair of coefficients. *)
module Make_with_betas (Params : Treeable.S) (_ : Betas) : sig
  (** Bias corrections computed on the host for step [step], starting at one. *)
  val corrections
    :  ?type_:Type.Precision.t
    -> step:int
    -> unit
    -> first_moment:Value.t * second_moment:Value.t

  module State : sig
    type t = params:Params.t * first_moment:Params.t * second_moment:Params.t

    include Treeable.S with type t := t

    val params : t -> Params.t
  end

  (** The original parameters and two independent trees of zero moments on the host. Call
      once outside the training step. *)
  val init : Params.t -> State.t

  (** Construct the two zero moments inside [jit] or [pmap]. The only runtime input is the
      parameter tree. *)
  val%fox init_on_device
    :  (Params.t[@fox.spec params_spec])
    -> (State.t[@fox.spec state_spec])

  (** Clip all leaves by a common factor so the combined L2 norm is at most [max_norm].
      Returns the same tree structure. If any gradient is infinite or NaN, every element
      of the result is NaN. *)
  val%fox clip_by_global_norm
    :  max_norm:(float[@static])
    -> (Params.t[@fox.spec params_spec])
    -> (Params.t[@fox.spec params_spec])

  (** Gradient of the mean of one equally weighted scalar loss per replica. Start from the
      gradients of the local inputs, after differentiating any communication in the model.
      Each split shard has its own gradient. Sum contributions for copies of that shard
      along its replicated axes only, then divide by the total replica count. The pullback
      of [Fox_nn.gather_shards] already sums on split axes. A fully replicated leaf gets
      the ordinary mean. Do not pre-average the gradients. *)
  val%fox average_sharded_gradients
    :  layout:(Sharding.Tree.t[@static])
    -> (Params.t[@fox.spec params_spec])
    -> (Params.t[@fox.spec params_spec])

  (** Clip a tree of local gradient shards against the norm of the global tensors. First
      average or sum the contributions of different examples, so copies of the same
      logical shard agree. A replicated leaf counts once. Padding contributes nothing and
      returns zero. Nonfinite logical gradients propagate as in [clip_by_global_norm]. All
      replicas must use the same layout and threshold. *)
  val%fox clip_shards_by_global_norm
    :  layout:(Sharding.Tree.t[@static])
    -> max_norm:(float[@static])
    -> (Params.t[@fox.spec params_spec])
    -> (Params.t[@fox.spec params_spec])

  val%fox sgd
    :  learning_rate:(Value.t[@shape []])
    -> gradients:(Params.t[@fox.spec params_spec])
    -> (Params.t[@fox.spec params_spec])
    -> (Params.t[@fox.spec params_spec])

  (** Adam with the configured coefficients and [eps=1e-8]. *)
  val%fox adam
    :  ?eps:(float[@static])
    -> (unit[@static])
    -> learning_rate:(Value.t[@shape []])
    -> corrections:
         (first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    -> gradients:(Params.t[@fox.spec params_spec])
    -> (State.t[@fox.spec state_spec])
    -> (State.t[@fox.spec state_spec])

  (** Adam with decoupled weight decay. By default every leaf decays. Supply [decay_if] to
      select parameters by shape, for instance to exclude normalization gains and biases.
      The predicate runs during tracing and has no effect on the moments. For sharded
      parameters, it sees each local shard's shape, including padding. *)
  val%fox adamw
    :  ?decay_if:((Shape.t -> bool)[@static])
    -> ?eps:(float[@static])
    -> weight_decay:(float[@static])
    -> (unit[@static])
    -> learning_rate:(Value.t[@shape []])
    -> corrections:
         (first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    -> gradients:(Params.t[@fox.spec params_spec])
    -> (State.t[@fox.spec state_spec])
    -> (State.t[@fox.spec state_spec])

  (** Replicate the weights but distribute both Adam moments over the global replica axis.
      Use the same replica count until [gather] restores a full state. *)
  module Sharded : sig
    (** Initialize inside [pmap] with replicated parameters. Each replica constructs just
        its zero-filled, padded slice of each moment. *)
    val%fox init_on_device
      :  (Params.t[@fox.spec params_spec])
      -> (State.t[@fox.spec state_spec])

    (** Split a full host state before upload. Each replica gets one contiguous piece of
        each moment, zero-padded for uneven lengths. *)
    val of_state : replica:int -> replicas:int -> State.t -> State.t

    (** Reconstruct a full host state for a portable checkpoint. Call this on all
        processes with one shard per local device in client order. Device values must
        belong to that client and device. Host shards are identified by position alone.
        Only process zero receives [Some]. A single process assembles all pieces on the
        host. Distributed workers gather one moment leaf at a time, releasing its device
        buffers before the next one. Reuse [let save = gather ~client] across checkpoints
        to share compiled collectives. *)
    val gather : client:Openxla.Client.t -> State.t iarray -> State.t option

    (** Supply the local full-size gradients to each replica. This step averages gradients
        with reduce-scatter, optionally clips the global mean by its combined L2 norm,
        updates each shard and gathers the new weights. [decay_if] sees the original
        parameter shapes. *)
    val%fox adamw
      :  ?max_norm:(float[@static])
      -> ?decay_if:((Shape.t -> bool)[@static])
      -> ?eps:(float[@static])
      -> weight_decay:(float[@static])
      -> (unit[@static])
      -> learning_rate:(Value.t[@shape []])
      -> corrections:
           (first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
      -> gradients:(Params.t[@fox.spec params_spec])
      -> (State.t[@fox.spec state_spec])
      -> (State.t[@fox.spec state_spec])
  end
end

(** Use [beta1=0.9] and [beta2=0.999]. *)
module Make (Params : Treeable.S) :
    module type of Make_with_betas (Params) (Default_betas)

(** Muon with a Nesterov update and five Polar Express iterations. Each batch element is a
    full [outputs; inputs] weight matrix, independently normalized. Use this on hidden
    projections, with a separate optimizer for embeddings, gains and the language-model
    head. Average gradients across replicas before calling [update]. Flattened optimizer
    shards are not full matrices. *)
module Muon : sig
  (** Host scalars [momentum] and [weight_decay] fix the update rule. [weights],
      [velocity], [gradients] and [learning_rate] must be Float32. Initialize [velocity]
      to zeros. The step size scales by [sqrt (max 1 (outputs / inputs))].

      Matrix products inside Polar Express use Bfloat16 operands. The matching OpenXLA
      adapter preserves the intermediate rounding in the linear terms as well. *)
  val%fox update
    :  momentum:(float[@static])
    -> weight_decay:(float[@static])
    -> learning_rate:(Value.t[@shape []])
    -> weights:(Value.t[@shape [ matrices; outputs; inputs ]])
    -> velocity:(Value.t[@shape [ matrices; outputs; inputs ]])
    -> gradients:(Value.t[@shape [ matrices; outputs; inputs ]])
    -> weights:(Value.t[@shape [ matrices; outputs; inputs ]])
       * velocity:(Value.t[@shape [ matrices; outputs; inputs ]])

  type orthogonalization =
    | Polar_express
    | Newton_schulz

  (** NorMuon rescales each row of a tall or square update, or each column of a wide
      update, by its running RMS before restoring the matrix's Frobenius norm. Initialize
      [second_moment] as Float32 zeros of shape [matrices; max outputs inputs]. [beta2] is
      the decay of this average. [Polar_express] uses the same five polynomials as
      [update]. [Newton_schulz] uses twelve iterations as in modded-nanoGPT's optimization
      track. *)
  val%fox normuon
    :  orthogonalization:(orthogonalization[@static])
    -> momentum:(float[@static])
    -> beta2:(float[@static])
    -> weight_decay:(float[@static])
    -> learning_rate:(Value.t[@shape []])
    -> weights:(Value.t[@shape [ matrices; outputs; inputs ]])
    -> velocity:(Value.t[@shape [ matrices; outputs; inputs ]])
    -> gradients:(Value.t[@shape [ matrices; outputs; inputs ]])
    -> second_moment:(Value.t[@shape [ matrices; neurons ]])
    -> weights:(Value.t[@shape [ matrices; outputs; inputs ]])
       * velocity:(Value.t[@shape [ matrices; outputs; inputs ]])
       * second_moment:(Value.t[@shape [ matrices; neurons ]])
end
