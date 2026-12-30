open! Core
open! Ox
open! Fox_core
open! Training

let%expect_test "raw byte windows stay on their side of the held-out split" =
  let data = String.make 90 '\255' ^ String.init 10 ~f:Char.of_int_exn in
  let corpus = Corpus.create data ~context:3 ~batch:1 in
  let rng = Splittable_random.of_int 17 in
  let training = Corpus.sample corpus ~rng in
  print_s [%message (training : Value.t)];
  [%expect {| (training (Tensor ((255 255 255 255)) (dims (1 4)) (type_ Int64))) |}];
  let held_out = Corpus.validation corpus ~batches:3 in
  print_s [%message (held_out : Value.t iarray)];
  [%expect
    {|
    (held_out
     ((Tensor ((0 1 2 3)) (dims (1 4)) (type_ Int64))
      (Tensor ((3 4 5 6)) (dims (1 4)) (type_ Int64))
      (Tensor ((6 7 8 9)) (dims (1 4)) (type_ Int64))))
    |}];
  let joined = Corpus.create ~split_byte:4 "ABCDEFGH" ~context:3 ~batch:1 in
  let split_byte = Corpus.split_byte joined in
  let training = Corpus.sample joined ~rng in
  let held_out = Corpus.validation joined ~batches:1 in
  print_s [%message (split_byte : int) (training : Value.t) (held_out : Value.t iarray)];
  [%expect
    {|
    ((split_byte 4)
     (training (Tensor ((65 66 67 68)) (dims (1 4)) (type_ Int64)))
     (held_out ((Tensor ((69 70 71 72)) (dims (1 4)) (type_ Int64)))))
    |}]
;;

let%expect_test "the target byte stays out of planning, compact and full AdamW agree" =
  let config = { Network.Config.tiny with layers = 1 } in
  let model = Network.create ~config ~seed:123 in
  let row target =
    Tensor.indices [: 1; 10; 3; 9; 5; 4; 3; 1; 9; 9; 5; target :]
    |> Tensor.reshape ~dims:[: 1; 12 :]
    |> Value.of_tensor
  in
  let plan = Fox.jit ~result:`Host (Training.plan ~config) in
  let window = row 3 in
  let ~boundaries, ~required = plan model.outer window in
  let ~boundaries:other, ~required:_ = plan model.outer (row 255) in
  print_s [%message (boundaries : Value.t) (other : Value.t)];
  [%expect
    {|
    ((boundaries
      (Tensor ((true false false true true false true true true false true))
       (dims (1 11)) (type_ Bool)))
     (other
      (Tensor ((true false false true true false true true true false true))
       (dims (1 11)) (type_ Bool))))
    |}];
  let slots = Value.to_i64_exn required |> I64.to_int_exn in
  let state = State.create model in
  let schedule = Schedule.create ~step:1 ~learning_rate:0.0003 in
  let run ~slots ?boundaries () =
    let update = Fox.jit ~result:`Host (Training.step ~config ~slots) in
    let ~state, ~metrics = update ?boundaries state schedule window in
    let leaves tree = Value_tree.flatten tree |> List.map ~f:Value.to_tensor_exn in
    leaves (State.tree_of_t state) @ leaves (Metrics.tree_of_t metrics)
  in
  let full = run ~slots:11 () in
  let compact = run ~slots ~boundaries () in
  let agree = List.for_all2_exn full compact ~f:(fun a b -> Tensor.allclose a b) in
  print_s [%message (slots : int) (agree : bool)];
  [%expect {| ((slots 7) (agree true)) |}]
;;
