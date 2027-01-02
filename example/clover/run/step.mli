(** Synchronous data-parallel Adam updates. *)

open! Core
open! Ox
open! Fox_core
module State : Treeable.S

val initial : recipe:Recipe.t -> seed:int -> scan:bool -> State.t

(** Check the stored layout against the traced initializer, then read the state into host
    memory. Both optimizer layouts save full moments. *)
val load_exn
  :  recipe:Recipe.t
  -> scan:bool
  -> path:string
  -> step:int * seed:int * state:State.t

type t = private
  { train_step : unit -> float
  ; validation_loss : unit -> float
  ; save : path:string -> unit
  }

type initialization =
  | Host of State.t
  | On_device of { scan : bool }

(** Initialize on each replica with the same key at step zero, or upload a host state
    once. Each compiled update accumulates gradients and applies Adam. Only weights and
    moments persist between updates. [start] counts completed updates. Checkpoints include
    the optimizer state, seed and step. Use the same data and replica layout when
    resuming. *)
val with_trainer
  :  client:Openxla.Client.t
  -> recipe:Recipe.t
  -> execution:Clover_model.Execution.t
  -> shard_optimizer:bool
  -> online_loss:bool
  -> data:Climbmix.t
  -> seed:int
  -> start:int
  -> initialization
  -> f:(t -> 'a)
  -> 'a
