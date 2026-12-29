(** Optimizers on parameter trees. All leaves must use the same precision, Float or
    Float32. Cast to Bfloat16 only within the forward pass. Pass changing rates and
    corrections as scalar inputs to the JIT. *)

open! Core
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

  (** Clip all leaves by a common factor so the combined L2 norm is at most [max_norm].
      Returns the same tree structure. If any gradient is infinite or NaN, every element
      of the result is NaN. *)
  val%fox clip_by_global_norm
    :  max_norm:(float[@static])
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
      The predicate runs during tracing and has no effect on the moments. *)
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
end

(** Use [beta1=0.9] and [beta2=0.999]. *)
module Make (Params : Treeable.S) :
    module type of Make_with_betas (Params) (Default_betas)
