open! Core
open! Fox_core

let parse ~(config : Model.Config.t) line =
  let id = Int.of_string line in
  if id < 0 || id >= config.vocabulary then raise_s [%message "Invalid token" (id : int)];
  id
;;

let batch ~batch_size ~context ~offset ids =
  Iarray.init batch_size ~f:(fun row ->
    Iarray.sub ids ~pos:(offset + (row * context)) ~len:(context + 1) |> Tensor.indices)
  |> Tensor.stack
  |> Value.of_tensor
;;

let first ~batch_size ~path ~(config : Model.Config.t) =
  In_channel.with_file path ~f:(fun channel ->
    Iarray.init
      ((batch_size * config.context) + 1)
      ~f:(fun i ->
        match In_channel.input_line channel with
        | Some line -> parse ~config line
        | None -> raise_s [%message "Missing next-token ID" (i : int)])
    |> batch ~batch_size ~context:config.context ~offset:0)
;;

let split ~batch_size ~context tokens =
  let batches ~batch_size ~offset ~length =
    let n = (length - 1) / context / batch_size in
    if n <= 0
    then invalid_arg "Expected at least one complete batch on each side of the split";
    Iarray.init n ~f:(fun i ->
      batch ~batch_size ~context ~offset:(offset + (i * batch_size * context)) tokens)
  in
  let length = Iarray.length tokens in
  let cut = length * 9 / 10 in
  let training = batches ~batch_size ~offset:0 ~length:cut in
  let validation = batches ~batch_size:1 ~offset:cut ~length:(length - cut) in
  ~training, ~validation
;;

let epoch ~batch_size ~path ~(config : Model.Config.t) =
  In_channel.read_lines path
  |> Iarray.of_list_map ~f:(parse ~config)
  |> split ~batch_size ~context:config.context
;;

let%expect_test "successive windows share one token, but the two splits share none" =
  let tokens = Iarray.init 30 ~f:Fn.id in
  let ~training, ~validation = split ~batch_size:1 ~context:2 tokens in
  let show x = print_s [%sexp (Value.to_tensor_exn x : Tensor.t)] in
  show training.:(0);
  show training.:(1);
  [%expect {|
    ((0 1 2))
    ((2 3 4))
    |}];
  show training.:(Iarray.length training - 1);
  show validation.:(0);
  [%expect {|
    ((24 25 26))
    ((27 28 29))
    |}];
  let ~training, ~validation = split ~batch_size:2 ~context:2 tokens in
  show training.:(0);
  show training.:(Iarray.length training - 1);
  show validation.:(0);
  [%expect {|
    ((0 1 2) (2 3 4))
    ((20 21 22) (22 23 24))
    ((27 28 29))
    |}]
;;
