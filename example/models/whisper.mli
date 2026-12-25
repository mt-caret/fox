(** A miniature Whisper encoder and causal cross-attention decoder. *)

open! Core
open! Fox_core

(** The inputs are [1; 8; 4] synthetic log-mel features and [1; time] Int64 token IDs. The
    example prompt [0; 3; 1] produces logits of shape [1; 3; 6]. *)
val example : (Value.t * Value.t) Model.t
