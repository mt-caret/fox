open! Core
open! Fox_core

let parse ~(config : Model.Config.t) line =
  let id = Int.of_string line in
  if id < 0 || id >= config.vocabulary then raise_s [%message "Invalid token" (id : int)];
  id
;;

let window ids =
  Tensor.indices ids |> Tensor.reshape ~dims:[: 1; Iarray.length ids :] |> Value.of_tensor
;;

let first ~path ~(config : Model.Config.t) =
  In_channel.with_file path ~f:(fun channel ->
    Iarray.init (config.context + 1) ~f:(fun i ->
      match In_channel.input_line channel with
      | Some line -> parse ~config line
      | None -> raise_s [%message "Missing next-token ID" (i : int)])
    |> window)
;;

let split ~context tokens =
  let windows ~offset ~length =
    if length <= context
    then invalid_arg "Expected at least one complete window on each side of the split";
    Iarray.init
      ((length - 1) / context)
      ~f:(fun i ->
        Iarray.sub tokens ~pos:(offset + (i * context)) ~len:(context + 1) |> window)
  in
  let length = Iarray.length tokens in
  let cut = length * 9 / 10 in
  let training = windows ~offset:0 ~length:cut in
  let validation = windows ~offset:cut ~length:(length - cut) in
  ~training, ~validation
;;

let epoch ~path ~(config : Model.Config.t) =
  In_channel.read_lines path
  |> Iarray.of_list_map ~f:(parse ~config)
  |> split ~context:config.context
;;

let%expect_test "successive windows share one token, but the two splits share none" =
  let ~training, ~validation = split ~context:2 (Iarray.init 30 ~f:Fn.id) in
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
    |}]
;;
