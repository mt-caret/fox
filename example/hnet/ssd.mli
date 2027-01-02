(** Mamba-2's state space dual for one shared group of read and write vectors. [block]
    partitions time for computation, independently of H-Net boundaries. *)

open! Core
open! Ox
open! Fox_core

(** With a zero initial state, each head evolves as
    [state = exp(log_decay) * state + outer(write, input)] and emits [read @ state].
    Supply the already discretized inputs, i.e. [dt * x]. With [mixed], inputs must be
    Float32. Within-block products use Bfloat16 operands. Block states and recurrences
    between blocks stay Float32. *)
val%fox scan
  :  mixed:(bool[@static])
  -> block:(int[@static])
  -> log_decay:(Value.t[@shape [ batch; heads; time ]])
  -> write:(Value.t[@shape [ batch; time; state ]])
  -> read:(Value.t[@shape [ batch; time; state ]])
  -> (Value.t[@shape [ batch; heads; time; depth ]])
  -> (Value.t[@shape [ batch; heads; time; depth ]])
