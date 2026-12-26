(** Spectral features for the Free Spoken Digit Dataset. *)

open! Core

val frames : int
val bands : int

(** Sample evenly spaced Hann windows from an 8 kHz recording. Return a [frames] by
    [bands] array of log powers at mel-spaced frequencies, standardized per recording. *)
val of_samples : float array -> float array array
