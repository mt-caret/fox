(** A one-block nanoGPT decoder with two attention heads and learned absolute positions. *)

open! Core
open! Fox_core

(** The inputs are a [6; 8] float embedding table shared with the output projection and
    [1; time] Int64 token IDs. The example prompt [1; 4; 1; 2] produces logits of shape
    [1; 4; 6]. The position table supports up to eight tokens. *)
val example : (Value.t * Value.t) Model.t

(** Predict the next token in two interleaved modulo-six counters given the first two
    values. Validation sequences start with unseen pairs of counter values. *)
val training : Value.t Training.t

(** Character-level language modeling on Tiny Shakespeare. Sample 32-character windows
    from the first 90% of the text and evaluate on a fixed sample of the final 10%. *)
val dataset : unit -> Value.t Training.t
