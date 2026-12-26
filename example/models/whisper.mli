(** A miniature Whisper encoder and causal cross-attention decoder. *)

open! Core
open! Fox_core

(** The inputs are [1; 8; 4] synthetic log-mel features and [1; time] Int64 token IDs. The
    example prompt [0; 3; 1] produces logits of shape [1; 3; 6]. *)
val example : (Value.t * Value.t) Model.t

(** Transcribe two tones with teacher forcing. Validation uses independent noise
    realizations for each ordered pair of tones. *)
val training : (Value.t * Value.t) Training.t

(** Predict one digit per recording on the Free Spoken Digit Dataset. The inputs are
    spectral features and a fixed two-token transcription prompt. *)
val dataset : unit -> (Value.t * Value.t) Training.t
