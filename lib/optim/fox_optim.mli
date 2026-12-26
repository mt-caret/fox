(** Optimizers on parameter trees. All leaves must use the same precision, Float or
    Float32. Cast to Bfloat16 only within the forward pass. Pass changing rates and
    corrections as scalar inputs to the JIT. *)

open! Core
open! Fox_core

(** Host-side bias correction factors for step [step], starting at one. The defaults are
    [beta1=0.9] and [beta2=0.999]. Supply the same coefficients to [adam] or [adamw]. *)
val corrections
  :  ?type_:Type.Precision.t
  -> ?beta1:float
  -> ?beta2:float
  -> step:int
  -> unit
  -> Value.t * Value.t

(** Linear warmup over the first [warmup_steps] updates, then cosine decay. Steps start at
    zero. The final rate applies from [steps - 1] onwards. *)
val cosine_decay
  :  warmup_steps:int
  -> steps:int
  -> peak:float
  -> final:float
  -> step:int
  -> float

module Make (Params : Treeable.S) : sig
  module State : Treeable.S with type t = Params.t * (Params.t * Params.t)

  (** The original parameters and two independent trees of zero moments on the host. Call
      once outside the training step. *)
  val init : Params.t -> State.t

  (** Clip all leaves by a common factor so the combined L2 norm is at most [max_norm].
      Takes a gradient tree and returns a tree of the same structure. *)
  val clip_by_global_norm : max_norm:float -> Params.t -> Params.t

  val sgd : learning_rate:Value.t -> gradients:Params.t -> Params.t -> Params.t

  (** Adam with the default coefficients of [corrections] and [eps=1e-8]. *)
  val adam
    :  ?beta1:float
    -> ?beta2:float
    -> ?eps:float
    -> learning_rate:Value.t
    -> corrections:Value.t * Value.t
    -> gradients:Params.t
    -> State.t
    -> State.t

  (** Adam with decoupled weight decay applied to every parameter. *)
  val adamw
    :  ?beta1:float
    -> ?beta2:float
    -> ?eps:float
    -> weight_decay:float
    -> learning_rate:Value.t
    -> corrections:Value.t * Value.t
    -> gradients:Params.t
    -> State.t
    -> State.t
end
