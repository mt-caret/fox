open! Core

let frames = 32
let bands = 32
let sample_rate = 8_000.
let window = 160

let hann =
  Array.init window ~f:(fun i ->
    0.5
    -. (0.5 *. Float.cos (2. *. Float.pi *. Float.of_int i /. Float.of_int (window - 1))))
;;

let coefficients =
  let nyquist = sample_rate /. 2. in
  let mel_range = Float.log (1. +. (nyquist /. 700.)) in
  Array.init bands ~f:(fun band ->
    let fraction = Float.of_int (band + 1) /. Float.of_int (bands + 1) in
    let hz = 700. *. (Float.exp (fraction *. mel_range) -. 1.) in
    2. *. Float.cos (2. *. Float.pi *. hz /. sample_rate))
;;

(* Goertzel's recurrence evaluates one Fourier component without computing the full
   spectrum. The coefficient is twice the cosine of the angular frequency. *)
let power samples coefficient =
  let prev = ref 0. in
  let prev2 = ref 0. in
  for i = 0 to Array.length samples - 1 do
    let next = samples.(i) +. (coefficient *. !prev) -. !prev2 in
    prev2 := !prev;
    prev := next
  done;
  Float.square !prev +. Float.square !prev2 -. (coefficient *. !prev *. !prev2)
;;

let of_samples samples =
  let length = Array.length samples in
  let features =
    Array.init frames ~f:(fun frame ->
      let start = frame * Int.max 0 (length - window) / (frames - 1) in
      let samples =
        Array.mapi hann ~f:(fun i weight ->
          if start + i < length then weight *. samples.(start + i) else 0.)
      in
      Array.map coefficients ~f:(fun coefficient ->
        Float.log (1e-8 +. power samples coefficient)))
  in
  let mean f =
    Array.sum (module Float) features ~f:(Array.sum (module Float) ~f)
    /. Float.of_int (frames * bands)
  in
  let average = mean Fn.id in
  let center x = x -. average in
  let std = Float.sqrt (mean (fun x -> Float.square (center x))) in
  Array.map features ~f:(Array.map ~f:(fun x -> center x /. (std +. 1e-6)))
;;

let%test_unit "sinusoid concentrates its power at the matching frequency" =
  let omega bin = 2. *. Float.pi *. Float.of_int bin /. Float.of_int window in
  let tone = Array.init window ~f:(fun i -> Float.sin (omega 10 *. Float.of_int i)) in
  let energy bin = power tone (2. *. Float.cos (omega bin)) in
  let expected = Float.square (Float.of_int window /. 2.) in
  assert (Float.(abs (energy 10 - expected) < 1e-6));
  assert (Float.(abs (energy 11) < 1e-6))
;;
