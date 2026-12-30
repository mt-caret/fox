open! Core
open! Ox

module Preset = struct
  type t =
    | Tiny
    | Probe
    | Scaled
    | Reference
  [@@deriving enumerate, sexp]
end

type t =
  { config : Clover_model.Config.t
  ; batch_size : int
  ; micro_batch_size : int
  ; updates : int
  ; warmup : int
  ; cooldown : int
  ; validate_every : int
  ; save_every : int
  }
[@@deriving sexp_of]

let create ?batch_size ?micro_batch_size ?(climbmix = false) preset =
  let defaults =
    match (preset : Preset.t) with
    | Tiny ->
      { config = Clover_model.Config.tiny
      ; batch_size = 8
      ; micro_batch_size = 4
      ; updates = 60
      ; warmup = 5
      ; cooldown = 10
      ; validate_every = 10
      ; save_every = 60
      }
    | Probe ->
      { config = Clover_model.Config.probe
      ; batch_size = 4
      ; micro_batch_size = 2
      ; updates = 20
      ; warmup = 2
      ; cooldown = 5
      ; validate_every = 5
      ; save_every = 20
      }
    | Scaled ->
      { config = Clover_model.Config.scaled
      ; batch_size = 8
      ; micro_batch_size = 1
      ; updates = 200
      ; warmup = 20
      ; cooldown = 20
      ; validate_every = 20
      ; save_every = 200
      }
    | Reference ->
      { config = Clover_model.Config.reference
      ; batch_size = 512
      ; micro_batch_size = 32
      ; updates = 590_000
      ; warmup = 2_000
      ; cooldown = 20_000
      ; validate_every = 200
      ; save_every = 20_000
      }
  in
  let config =
    match climbmix with
    | true -> { defaults.config with vocabulary = 32_000 }
    | false -> defaults.config
  in
  let batch_size = Option.value batch_size ~default:defaults.batch_size in
  let micro_batch_size =
    Option.value micro_batch_size ~default:defaults.micro_batch_size
  in
  if batch_size <= 0
     || batch_size > Int.max_value / (config.context + 1) / defaults.updates
     || micro_batch_size <= 0
     || batch_size % micro_batch_size <> 0
  then
    raise_s
      [%message "Invalid CloverLM batch" (batch_size : int) (micro_batch_size : int)];
  { defaults with config; batch_size; micro_batch_size }
;;

let tokens_per_update t = t.batch_size * t.config.context

let accumulation t ~replicas =
  let microbatches = t.batch_size / t.micro_batch_size in
  if replicas <= 0 || microbatches % replicas <> 0
  then
    raise_s
      [%message
        "CloverLM requires the same number of microbatches per replica"
          (microbatches : int)
          (replicas : int)];
  microbatches / replicas
;;

let learning_rate t ~step =
  if step < 1 || step > t.updates
  then invalid_arg "CloverLM: step outside training schedule";
  (* SequentialLR sets the initial rate before the first optimizer call, then advances
     once after each update. Its final zero is reached after the last update. *)
  let elapsed = step - 1 in
  let peak = 0.003 in
  if elapsed < t.warmup
  then peak *. (0.001 +. (0.999 *. Float.of_int elapsed /. Float.of_int t.warmup))
  else if elapsed < t.updates - t.cooldown
  then peak
  else peak *. Float.of_int (t.updates - elapsed) /. Float.of_int t.cooldown
;;

module%test _ = struct
  open! Expect_test_helpers_core

  let reference = create Reference

  let%expect_test "the reference update processes 512 contexts in two rounds on eight \
                   replicas"
    =
    let accumulation = accumulation reference ~replicas:8 in
    let tokens = tokens_per_update reference in
    let total = reference.updates * tokens in
    print_s [%message (accumulation : int) (tokens : int) (total : int)];
    [%expect
      {|
      ((accumulation 2)
       (tokens       524288)
       (total        309329920000))
      |}]
  ;;

  let%expect_test "SequentialLR at the first update and on both sides of each milestone" =
    let rate step = learning_rate reference ~step in
    print_s [%message (rate 1 : float) (rate 2000 : float) (rate 2001 : float)];
    [%expect
      {|
      (("rate 1"    3E-06)
       ("rate 2000" 0.0029985015)
       ("rate 2001" 0.003))
      |}];
    print_s [%message (rate 570001 : float) (rate 570002 : float) (rate 590000 : float)];
    [%expect
      {|
      (("rate 570001" 0.003)
       ("rate 570002" 0.00299985)
       ("rate 590000" 1.5E-07))
      |}]
  ;;

  let%expect_test "uneven replica counts fail before allocating weights" =
    require_does_raise (fun () -> accumulation reference ~replicas:3);
    [%expect
      {|
      ("CloverLM requires the same number of microbatches per replica"
       (microbatches 16)
       (replicas     3))
      |}]
  ;;
end
