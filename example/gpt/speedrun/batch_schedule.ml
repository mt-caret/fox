open! Core
open! Ox

module Stage = struct
  type t =
    { start : int
    ; count : int
    ; rate_scale : float
    }
  [@@deriving sexp_of]

  let of_string s =
    let ~start, ~count, ~scale =
      match String.split s ~on:',' with
      | [ start; count ] -> ~start, ~count, ~scale:"1"
      | [ start; count; scale ] -> ~start, ~count, ~scale
      | _ -> invalid_arg "Expected STEP,COUNT or STEP,COUNT,RATE_SCALE"
    in
    let start = Int.of_string start in
    let count = Int.of_string count in
    let rate_scale = Float32.to_float (Float32.of_float (Float.of_string scale)) in
    if start <= 1
       || count <= 0
       || not (Float.is_finite rate_scale && Float.(rate_scale > 0.))
    then invalid_arg "Expected a stage after update one with a positive count and rate";
    { start; count; rate_scale }
  ;;
end

type t =
  { first_microbatch : int
  ; count : int
  ; rate_scale : float
  }
[@@deriving sexp_of]

let create ~initial_count ~steps ~schedule_steps stages =
  if initial_count <= 0 || steps <= 0 || steps > schedule_steps
  then invalid_arg "Invalid accumulation or step count";
  let (_ : int) =
    List.fold stages ~init:1 ~f:(fun prev (stage : Stage.t) ->
      if stage.start <= prev || stage.start > schedule_steps
      then raise_s [%message "Stages must increase within the schedule" (stage : Stage.t)];
      stage.start)
  in
  let remaining = ref stages in
  let current : Stage.t ref =
    ref { Stage.start = 1; count = initial_count; rate_scale = 1. }
  in
  let next = ref 0 in
  Iarray.init steps ~f:(fun i ->
    (match !remaining with
     | stage :: rest when stage.start = i + 1 ->
       current := stage;
       remaining := rest
     | _ -> ());
    let { Stage.start = _; count; rate_scale } = !current in
    let first_microbatch = !next in
    if count > Int.max_value - first_microbatch then invalid_arg "Too many microbatches";
    next := first_microbatch + count;
    { first_microbatch; count; rate_scale })
;;

let%expect_test "larger batches pick up exactly where smaller updates ended" =
  let show ~steps =
    let plan =
      create
        ~initial_count:1
        ~steps
        ~schedule_steps:5
        (List.map [ "3,2,1.5"; "5,4" ] ~f:Stage.of_string)
    in
    print_s [%sexp (plan : t iarray)]
  in
  show ~steps:2;
  [%expect
    {|
    (((first_microbatch 0) (count 1) (rate_scale 1))
     ((first_microbatch 1) (count 1) (rate_scale 1)))
    |}];
  show ~steps:5;
  [%expect
    {|
    (((first_microbatch 0) (count 1) (rate_scale 1))
     ((first_microbatch 1) (count 1) (rate_scale 1))
     ((first_microbatch 2) (count 2) (rate_scale 1.5))
     ((first_microbatch 4) (count 2) (rate_scale 1.5))
     ((first_microbatch 6) (count 4) (rate_scale 1)))
    |}]
;;
