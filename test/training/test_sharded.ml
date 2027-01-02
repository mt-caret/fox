open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

module Params = struct
  type t =
    { matrix : Value.t [@shape [ 1; 5 ]]
    ; bias : Value.t [@shape []]
    }
  [@@deriving fox]
end

module Adam = Fox_optim.Make (Params)
module State = Adam.State

let state_spec = Fox.Spec.tree (module State)
let client = Openxla.Client.cpus ~count:3

let params ~matrix ~bias : Params.t =
  { matrix = Value.of_tensor (Tensor.of_list2_exn Float [ matrix ])
  ; bias = Value.of_float bias
  }
;;

let initial = Adam.init (params ~matrix:[ 2.; 2.; 2.; 2.; 2. ] ~bias:7.)

let%fox update (state : (State.t[@fox.spec state_spec])) (gradients : Params.t)
  : (State.t[@fox.spec state_spec])
  =
  let decay_if (shape : Shape.t) = Iarray.length shape.dims = 2 in
  (Adam.Sharded.adamw ~max_norm:1. ~decay_if ~eps:1. ~weight_decay:0.5 () [@fox])
    ~learning_rate:(Value.of_float 0.1)
    ~corrections:(Adam.corrections ~step:1 ())
    ~gradients
    state
;;

let sharded_update =
  let run = Fox.pmap ~client ~result:`Host update in
  let replica i = Adam.Sharded.of_state ~replica:i ~replicas:3 initial in
  let grad xs = params ~matrix:xs ~bias:0. in
  fun ~left ~right ->
    run
      [: replica 0, grad [ left; 0.; 0.; 0.; 0. ]
       ; replica 1, grad [ 0.; 0.; 0.; 0.; right ]
       ; replica 2, grad [ 0.; 0.; 0.; 0.; 0. ]
      :]
;;

let collect shards = Option.value_exn (Adam.Sharded.gather ~client shards)

let%expect_test "initialize the full moments or only the local padded slices" =
  let weights = State.params initial in
  let show ((~first_moment, ~second_moment, ..) : State.t) =
    print_s
      [%message
        "" ~first:(first_moment.matrix : Value.t) ~second:(second_moment.bias : Value.t)]
  in
  show (Fox.jit ~result:`Host Adam.init_on_device weights);
  [%expect
    {|
    ((first (Tensor ((0 0 0 0 0)) (dims (1 5)) (type_ Float)))
     (second (Tensor 0 Float)))
    |}];
  let shards =
    Fox.pmap
      ~client
      ~result:`Host
      Adam.Sharded.init_on_device
      [: weights; weights; weights :]
  in
  show shards.:(2);
  [%expect
    {|
    ((first (Tensor (0 0) (dims (2)) (type_ Float)))
     (second (Tensor (0) (dims (1)) (type_ Float))))
    |}];
  show (collect shards);
  [%expect
    {|
    ((first (Tensor ((0 0 0 0 0)) (dims (1 5)) (type_ Float)))
     (second (Tensor 0 Float)))
    |}]
;;

let rounded x =
  Value.to_typed_tensor_exn Float x
  |> Tensor.Typed.map Float ~f:(Float.round_decimal ~decimal_digits:7)
  |> Value.of_typed_tensor
;;

let show ((~params, ~first_moment, ~second_moment) : State.t) =
  print_s
    [%message
      ""
        ~matrix:(rounded params.matrix : Value.t)
        ~bias:(params.bias : Value.t)
        ~first:(rounded first_moment.matrix : Value.t)
        ~second:(rounded second_moment.matrix : Value.t)]
;;

let%expect_test "clip the global mean across shards and decay the original matrix only" =
  (* The mean gradient has nonzero entries on separate shards. Its global norm is five. *)
  let shards = sharded_update ~left:9. ~right:12. in
  Iarray.iter shards ~f:(fun (~first_moment, ..) ->
    print_s
      [%message
        ""
          ~matrix:(rounded first_moment.matrix : Value.t)
          ~bias:(first_moment.bias : Value.t)]);
  [%expect
    {|
    ((matrix (Tensor (0.06 0) (dims (2)) (type_ Float)))
     (bias (Tensor (0) (dims (1)) (type_ Float))))
    ((matrix (Tensor (0 0) (dims (2)) (type_ Float)))
     (bias (Tensor (0) (dims (1)) (type_ Float))))
    ((matrix (Tensor (0.08 0) (dims (2)) (type_ Float)))
     (bias (Tensor (0) (dims (1)) (type_ Float))))
    |}];
  show (collect shards);
  [%expect
    {|
    ((matrix (Tensor ((1.8625 1.9 1.9 1.9 1.8555556)) (dims (1 5)) (type_ Float)))
     (bias (Tensor 7 Float))
     (first (Tensor ((0.06 0 0 0 0.08)) (dims (1 5)) (type_ Float)))
     (second (Tensor ((0.00036 0 0 0 0.00064)) (dims (1 5)) (type_ Float))))
    |}];
  let huge = sharded_update ~left:9e200 ~right:12e200 in
  show (collect huge);
  [%expect
    {|
    ((matrix (Tensor ((1.8625 1.9 1.9 1.9 1.8555556)) (dims (1 5)) (type_ Float)))
     (bias (Tensor 7 Float))
     (first (Tensor ((0.06 0 0 0 0.08)) (dims (1 5)) (type_ Float)))
     (second (Tensor ((0.00036 0 0 0 0.00064)) (dims (1 5)) (type_ Float))))
    |}]
;;

let%expect_test "nonfinite gradients propagate from one shard to every weight" =
  let run left =
    let ~params, .. = collect (sharded_update ~left ~right:12.) in
    let nan_mask x =
      Value.to_typed_tensor_exn Float x
      |> Tensor.Typed.map Bool ~f:Float.is_nan
      |> Value.of_typed_tensor
    in
    print_s
      [%message
        ""
          ~matrix:(nan_mask params.matrix : Value.t)
          ~bias:(nan_mask params.bias : Value.t)]
  in
  run Float.infinity;
  [%expect
    {|
    ((matrix (Tensor ((true true true true true)) (dims (1 5)) (type_ Bool)))
     (bias (Tensor true Bool)))
    |}];
  run Float.nan;
  [%expect
    {|
    ((matrix (Tensor ((true true true true true)) (dims (1 5)) (type_ Bool)))
     (bias (Tensor true Bool)))
    |}]
;;

let%expect_test "save a three-way state and reload with two replicas" =
  let full = collect (sharded_update ~left:9. ~right:12.) in
  Test_checkpoint.with_file (fun path ->
    Fox_checkpoint.save (module State) ~path ~step:1 ~seed:42 full;
    let ~step, ~seed, ~state =
      Fox_checkpoint.load_exn (module State) ~path ~like:initial
    in
    let client = Openxla.Client.cpus ~count:2 in
    let shards =
      Iarray.init 2 ~f:(fun replica -> Adam.Sharded.of_state state ~replica ~replicas:2)
    in
    let restored = Option.value_exn (Adam.Sharded.gather ~client shards) in
    print_s [%message (step : int) (seed : int)];
    show restored);
  [%expect
    {|
    ((step 1)
     (seed 42))
    ((matrix (Tensor ((1.8625 1.9 1.9 1.9 1.8555556)) (dims (1 5)) (type_ Float)))
     (bias (Tensor 7 Float))
     (first (Tensor ((0.06 0 0 0 0.08)) (dims (1 5)) (type_ Float)))
     (second (Tensor ((0.00036 0 0 0 0.00064)) (dims (1 5)) (type_ Float))))
    |}]
;;

let%expect_test "check checkpoint shard placement before downloading any moments" =
  let first_moment = params ~matrix:[ 1.; 2.; 3.; 4.; 5. ] ~bias:6. in
  let ~params, ~second_moment, .. = initial in
  let state = ~params, ~first_moment, ~second_moment in
  let transfers = Fox_jit.Transfers.create () in
  let shards =
    Fox_jit.device_put_sharded (module State) ~client ~transfers (fun ~replica ->
      Adam.Sharded.of_state state ~replica ~replicas:3)
  in
  require_does_raise (fun () -> collect [: shards.:(2); shards.:(1); shards.:(0) :]);
  [%expect {| (Invalid_argument "Fox: expected local device 0, got 2") |}];
  let ~params, ~first_moment, .. = shards.:(1) in
  let ~second_moment, .. = shards.:(0) in
  let mixed = ~params, ~first_moment, ~second_moment in
  require_does_raise (fun () -> collect [: shards.:(0); mixed; shards.:(2) :]);
  [%expect {| (Invalid_argument "Fox: expected local device 1, got 0") |}];
  let other = Openxla.Client.cpus ~count:3 in
  require_does_raise (fun () -> Adam.Sharded.gather ~client:other shards);
  [%expect
    {| (Invalid_argument "Fox: device value belongs to a different OpenXLA client") |}];
  print_s [%sexp (Fox_jit.Transfers.downloads transfers : int)];
  [%expect {| 0 |}];
  let ~first_moment, .. = collect shards in
  print_s [%sexp (first_moment.matrix : Value.t)];
  [%expect {| (Tensor ((1 2 3 4 5)) (dims (1 5)) (type_ Float)) |}];
  Iarray.iter shards ~f:(fun state ->
    State.tree_of_t state |> Value_tree.flatten |> List.iter ~f:Fox_jit.release)
;;

let%expect_test "reject a nonexistent replica" =
  require_does_raise (fun () -> Adam.Sharded.of_state initial ~replica:2 ~replicas:2);
  [%expect
    {|
    (Invalid_argument
     "Fox_optim.Sharded.of_state: expected 0 <= replica < replicas")
    |}]
;;

let%expect_test "an empty parameter has no padding or updates" =
  let module Single = Fox_optim.Make (Value) in
  let empty = Value.of_tensor (Tensor.of_list Float []) in
  let state = Single.init empty in
  let shards =
    Iarray.init 3 ~f:(fun replica ->
      let local = Single.Sharded.of_state state ~replica ~replicas:3 in
      ( ~learning_rate:(Value.of_float 0.1)
      , ~corrections:(Single.corrections ~step:1 ())
      , ~gradients:empty
      , local ))
  in
  let updated =
    Fox.pmap ~client ~result:`Host (Single.Sharded.adamw ~weight_decay:0. ()) shards
  in
  let ~params, ~first_moment, ~second_moment =
    Option.value_exn (Single.Sharded.gather ~client updated)
  in
  print_s [%message (params : Value.t) (first_moment : Value.t) (second_moment : Value.t)];
  [%expect
    {|
    ((params (Tensor ((dims (0))) (dims (0)) (type_ Float)))
     (first_moment (Tensor ((dims (0))) (dims (0)) (type_ Float)))
     (second_moment (Tensor ((dims (0))) (dims (0)) (type_ Float))))
    |}]
;;
