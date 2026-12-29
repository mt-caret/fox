open! Core
open! Ox
open! Fox_core

type t =
  { train : Bigstring.t
  ; validation : Bigstring.t
  ; vocabulary : int
  }

let vocabulary t = t.vocabulary

let of_text text =
  let chars = String.fold text ~init:Char.Set.empty ~f:Set.add in
  let encode = Array.create ~len:256 0 in
  Set.to_list chars |> List.iteri ~f:(fun i c -> encode.(Char.to_int c) <- i);
  let n = String.length text in
  let tokens = Bigstring.create (2 * n) in
  String.iteri text ~f:(fun i c ->
    Bigstring.set_uint16_le_exn tokens ~pos:(2 * i) encode.(Char.to_int c));
  let boundary = 2 * (n * 9 / 10) in
  { train = Bigstring.sub_shared tokens ~len:boundary
  ; validation = Bigstring.sub_shared tokens ~pos:boundary
  ; vocabulary = Set.length chars
  }
;;

let load_shakespeare () = Fox_datasets.Datasets.shakespeare () |> of_text

let tokens t = function
  | `Train -> t.train
  | `Validation -> t.validation
;;

let length t ~split = Bigstring.length (tokens t split) / 2

let batch t ~split ~batch_size ~context ~seed ~step =
  let n = length t ~split in
  if batch_size <= 0 || context <= 0 || context >= n
  then
    raise_s
      [%message
        "Invalid nanoGPT batch"
          (batch_size : int)
          (context : int)
          (split : [ `Train | `Validation ])
          ~available_tokens:(n : int)];
  let rng = Splittable_random.of_int seed in
  let rng =
    match split with
    | `Train -> rng
    | `Validation -> Splittable_random.split rng
  in
  Splittable_random.perturb rng step;
  let starts =
    Iarray.init batch_size ~f:(fun _ ->
      Splittable_random.int rng ~lo:0 ~hi:(n - context - 1))
  in
  let data = tokens t split in
  let width = context + 1 in
  Tensor.Typed.I64.init_flat ~dims:[: batch_size; width :] ~f:(fun i ->
    let pos = starts.:(i / width) + (i % width) in
    I64.of_int (Bigstring.get_uint16_le data ~pos:(2 * pos)))
  |> Value.of_typed_tensor
;;

module%test _ = struct
  open! Expect_test_helpers_core

  let%expect_test "the alphabet includes characters found only in validation" =
    let t = of_text "bacbacbacbacbacbacad" in
    let sample ~step = batch t ~split:`Train ~batch_size:2 ~context:3 ~seed:7 ~step in
    let validation =
      batch t ~split:`Validation ~batch_size:1 ~context:1 ~seed:7 ~step:0
    in
    print_s
      [%message
        (vocabulary t : int)
          (sample ~step:0 : Value.t)
          (sample ~step:1 : Value.t)
          (sample ~step:0 : Value.t)
          (validation : Value.t)];
    [%expect
      {|
        (("vocabulary t" 4)
         ("sample ~step:0" (
           Tensor
           ((0 2 1 0)
            (2 1 0 2))
           (dims (2 4))
           (type_ Int64)))
         ("sample ~step:1" (
           Tensor
           ((2 1 0 2)
            (2 1 0 2))
           (dims (2 4))
           (type_ Int64)))
         ("sample ~step:0" (
           Tensor
           ((0 2 1 0)
            (2 1 0 2))
           (dims (2 4))
           (type_ Int64)))
         (validation (Tensor ((0 3)) (dims (1 2)) (type_ Int64))))
        |}]
  ;;

  let%expect_test "every window needs one extra token for the final label" =
    let t = of_text "abcdefghij" in
    require_does_raise (fun () ->
      batch t ~split:`Validation ~batch_size:1 ~context:1 ~seed:0 ~step:0);
    [%expect
      {|
        ("Invalid nanoGPT batch"
          (batch_size       1)
          (context          1)
          (split            Validation)
          (available_tokens 1))
        |}]
  ;;
end
