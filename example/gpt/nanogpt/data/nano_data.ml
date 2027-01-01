open! Core
open! Fox_core

type t =
  { train : Bigstring.t iarray
  ; validation : Bigstring.t iarray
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
  { train = [: Bigstring.sub_shared tokens ~len:boundary :]
  ; validation = [: Bigstring.sub_shared tokens ~pos:boundary :]
  ; vocabulary = Set.length chars
  }
;;

let load_shakespeare () = Fox_datasets.Datasets.shakespeare () |> of_text

let load_tokens ~directory =
  let map file =
    Fox_data.map_file_exn ~format:Uint16_le (Filename.concat directory file)
  in
  let train = map "train.bin" in
  let validation = map "val.bin" in
  { train = [: train :]; validation = [: validation :]; vocabulary = 50_304 }
;;

let load_fineweb ~shards =
  let module D = Fox_datasets.Datasets in
  if shards < 1 || shards > D.fineweb_train_shards
  then
    raise_s
      [%message
        "Invalid number of FineWeb training shards"
          (shards : int)
          ~maximum:(D.fineweb_train_shards : int)];
  let map index =
    let path = D.fineweb_shard ~index in
    let shard = Fox_data.map_file_exn ~format:Fineweb path in
    if index < D.fineweb_train_shards && Bigstring.length shard <> 200_000_000
    then
      raise_s
        [%message
          "Unexpected FineWeb shard size"
            (index : int)
            ~payload_bytes:(Bigstring.length shard : int)];
    shard
  in
  { train = Iarray.init shards ~f:(fun i -> map (i + 1))
  ; validation = [: map 0 :]
  ; vocabulary = 50_304
  }
;;

let tokens t = function
  | `Train -> t.train
  | `Validation -> t.validation
;;

let length t ~split =
  Iarray.fold (tokens t split) ~init:0 ~f:(fun n shard ->
    n + (Bigstring.length shard / 2))
;;

let batch
  ?(sequential = false)
  ?(replicas = 1)
  ?(replica = 0)
  ?(count = 1)
  t
  ~split
  ~batch_size
  ~context
  ~seed
  ~step
  =
  (* GPT-2 has 50,257 valid IDs even when the output table is padded. *)
  let data =
    Fox_data.create_exn
      ~replicas
      ~replica
      ~vocabulary:(Int.min 50_257 t.vocabulary)
      ~batch_size
      ~context
      ~order:(if sequential then Sequential else Random { seed })
      ~split
      (tokens t split)
  in
  (Fox_data.read_exn ~count data ~step).windows
;;

module%test _ = struct
  open! Expect_test_helpers_core

  let%expect_test "one continuous stream across headers and unequal shards" =
    let payload ~index data =
      Fox_data.payload_exn ~format:Fineweb ~file:(sprintf "shard-%d" index) data
    in
    let shard index ids =
      let n = List.length ids in
      let data = Bigstring.create (1024 + (2 * n)) in
      Bigstring.set_int32_le_exn data ~pos:0 20_240_520;
      Bigstring.set_int32_le_exn data ~pos:4 1;
      Bigstring.set_int32_le_exn data ~pos:8 n;
      List.iteri ids ~f:(fun i id ->
        Bigstring.set_uint16_le_exn data ~pos:(1024 + (2 * i)) id);
      payload ~index data
    in
    let train = [: shard 1 [ 1; 2; 3 ]; shard 2 [ 4; 5; 6; 7; 8 ]; shard 3 [ 9; 10 ] :] in
    let t =
      { train; validation = [: shard 0 [ 11; 12; 13; 14 ] :]; vocabulary = 50_304 }
    in
    print_s [%sexp (length t ~split:`Train : int)];
    [%expect {| 10 |}];
    let show split ~batch_size =
      batch ~sequential:true t ~split ~batch_size ~context:3 ~seed:0 ~step:0
      |> Value.to_tensor_exn
      |> fun x -> print_s [%sexp (x : Tensor.t)]
    in
    show `Train ~batch_size:3;
    [%expect {|
      ((1 2 3 4)
       (4 5 6 7)
       (7 8 9 10))
      |}];
    show `Validation ~batch_size:1;
    [%expect {| ((11 12 13 14)) |}];
    require_does_raise (fun () -> payload ~index:2 (Bigstring.create 14));
    [%expect
      {|
      ("Invalid FineWeb shard header"
        (file  shard-2)
        (bytes 14))
      |}]
  ;;

  let%expect_test "sequential windows overlap only at the next target" =
    let t = of_text "abcdefghijklmnopqrstuvwxyz" in
    let sample ~count ~step ~replicas ~replica =
      batch
        ~sequential:true
        ~replicas
        ~replica
        ~count
        t
        ~split:`Train
        ~batch_size:2
        ~context:3
        ~seed:7
        ~step
      |> Value.to_tensor_exn
    in
    let show ~count ~step ~replicas ~replica =
      print_s [%sexp (sample ~count ~step ~replicas ~replica : Tensor.t)]
    in
    show ~count:2 ~step:0 ~replicas:1 ~replica:0;
    [%expect
      {|
      ((0 1  2  3)
       (3 4  5  6)
       (6 7  8  9)
       (9 10 11 12))
      |}];
    show ~count:2 ~step:0 ~replicas:2 ~replica:1;
    [%expect {|
      ((3 4  5  6)
       (9 10 11 12))
      |}];
    show ~count:1 ~step:2 ~replicas:2 ~replica:0;
    [%expect {| ((12 13 14 15)) |}];
    require_does_raise (fun () -> sample ~count:2 ~step:2 ~replicas:2 ~replica:1);
    [%expect
      {|
      ("Sequential batch outside the stream"
        (split     Train)
        (step      2)
        (count     2)
        (available 3))
      |}]
  ;;

  let%expect_test "shards partition the original windows in order" =
    let t = of_text "bacbacbacbacbacbacad" in
    let sample ~replicas ~replica =
      batch ~replicas ~replica t ~split:`Train ~batch_size:2 ~context:3 ~seed:7 ~step:0
    in
    print_s [%sexp (sample ~replicas:1 ~replica:0 : Value.t)];
    [%expect
      {|
      (Tensor
        ((0 2 1 0)
         (2 1 0 2))
        (dims (2 4))
        (type_ Int64))
      |}];
    print_s [%sexp (sample ~replicas:2 ~replica:0 : Value.t)];
    [%expect {| (Tensor ((0 2 1 0)) (dims (1 4)) (type_ Int64)) |}];
    print_s [%sexp (sample ~replicas:2 ~replica:1 : Value.t)];
    [%expect {| (Tensor ((2 1 0 2)) (dims (1 4)) (type_ Int64)) |}];
    require_does_raise (fun () -> sample ~replicas:3 ~replica:0);
    [%expect
      {|
      ("Expected equal nonempty replica slices"
        (batch_size 2)
        (replicas   3)
        (replica    0))
      |}]
  ;;

  let%expect_test "a group keeps each replica's windows in step order" =
    let t = of_text "abcdefghijklmnopqrstuvwxyz" in
    let sample ~count ~step =
      batch
        ~replicas:2
        ~replica:1
        ~count
        t
        ~split:`Train
        ~batch_size:4
        ~context:3
        ~seed:7
        ~step
    in
    print_s [%sexp (sample ~count:1 ~step:0 : Value.t)];
    [%expect
      {|
      (Tensor
        ((16 17 18 19)
         (0  1  2  3))
        (dims (2 4))
        (type_ Int64))
      |}];
    print_s [%sexp (sample ~count:1 ~step:1 : Value.t)];
    [%expect
      {|
      (Tensor
        ((18 19 20 21)
         (1  2  3  4))
        (dims (2 4))
        (type_ Int64))
      |}];
    print_s [%sexp (sample ~count:2 ~step:0 : Value.t)];
    [%expect
      {|
      (Tensor
        ((16 17 18 19)
         (0  1  2  3)
         (18 19 20 21)
         (1  2  3  4))
        (dims (4 4))
        (type_ Int64))
      |}]
  ;;

  let%expect_test "the alphabet includes characters found only in validation" =
    let t = of_text "bacbacbacbacbacbacad" in
    let sample ~step = batch t ~split:`Train ~batch_size:2 ~context:3 ~seed:7 ~step in
    let validation =
      batch t ~split:`Validation ~batch_size:1 ~context:1 ~seed:7 ~step:0
    in
    print_s [%message (vocabulary t : int) (validation : Value.t)];
    [%expect
      {| (("vocabulary t" 4) (validation (Tensor ((0 3)) (dims (1 2)) (type_ Int64)))) |}];
    print_s [%message (sample ~step:0 : Value.t)];
    [%expect
      {|
      ("sample ~step:0" (
        Tensor
        ((0 2 1 0)
         (2 1 0 2))
        (dims (2 4))
        (type_ Int64)))
      |}];
    print_s [%message (sample ~step:1 : Value.t)];
    [%expect
      {|
      ("sample ~step:1" (
        Tensor
        ((2 1 0 2)
         (2 1 0 2))
        (dims (2 4))
        (type_ Int64)))
      |}];
    print_s [%message (sample ~step:0 : Value.t)];
    [%expect
      {|
      ("sample ~step:0" (
        Tensor
        ((0 2 1 0)
         (2 1 0 2))
        (dims (2 4))
        (type_ Int64)))
      |}]
  ;;

  let%expect_test "every window needs one extra token for the final label" =
    let t = of_text "abcdefghij" in
    require_does_raise (fun () ->
      batch t ~split:`Validation ~batch_size:1 ~context:1 ~seed:0 ~step:0);
    [%expect
      {|
      ("Invalid token batch"
        (batch_size       1)
        (context          1)
        (split            Validation)
        (available_tokens 1))
      |}]
  ;;

  let with_tokens ~train ~validation ~f =
    let directory = Filename_unix.temp_dir "nano_gpt" ".tokens" in
    Exn.protect
      ~finally:(fun () ->
        List.iter (Sys_unix.ls_dir directory) ~f:(fun file ->
          Core_unix.unlink (Filename.concat directory file));
        Core_unix.rmdir directory)
      ~f:(fun () ->
        Out_channel.write_all (Filename.concat directory "train.bin") ~data:train;
        Out_channel.write_all (Filename.concat directory "val.bin") ~data:validation;
        f ~directory)
  ;;

  let%expect_test "uint16 windows include the final token and GPT-2's end-of-text ID" =
    let t =
      with_tokens
        ~train:"\x00\x01\xff\x7f\x50\xc4"
        ~validation:"\x01\x00\x00\x01"
        ~f:load_tokens
    in
    let window split =
      let context = length t ~split - 1 in
      batch t ~split ~batch_size:1 ~context ~seed:1 ~step:0
    in
    print_s [%message (vocabulary t : int) (window `Train : Value.t)];
    [%expect
      {|
      (("vocabulary t" 50304)
       ("window `Train" (Tensor ((256 32767 50256)) (dims (1 3)) (type_ Int64))))
      |}];
    print_s [%message (window `Validation : Value.t)];
    [%expect {| ("window `Validation" (Tensor ((1 256)) (dims (1 2)) (type_ Int64))) |}]
  ;;

  let%expect_test "later shards preserve the draw order and include every row's target" =
    let tokens first =
      let data = Bigstring.create 64 in
      for i = 0 to 31 do
        Bigstring.set_uint16_le_exn data ~pos:(2 * i) (first + i)
      done;
      Bigstring.to_string data
    in
    let t = with_tokens ~train:(tokens 256) ~validation:(tokens 4096) ~f:load_tokens in
    let sample split =
      batch t ~replicas:4 ~replica:3 ~split ~batch_size:12 ~context:3 ~seed:1337 ~step:41
    in
    print_s [%sexp (sample `Train : Value.t)];
    [%expect
      {|
      (Tensor
        ((273 274 275 276)
         (271 272 273 274)
         (269 270 271 272))
        (dims (3 4))
        (type_ Int64))
      |}];
    print_s [%sexp (sample `Validation : Value.t)];
    [%expect
      {|
      (Tensor
        ((4120 4121 4122 4123)
         (4115 4116 4117 4118)
         (4109 4110 4111 4112))
        (dims (3 4))
        (type_ Int64))
      |}]
  ;;

  let%expect_test "catch an llm.c file before sampling its header" =
    let validation = Bytes.make 1028 '\000' in
    Stdlib.Bytes.set_int32_le validation 0 20_240_520l;
    Stdlib.Bytes.set_int32_le validation 4 1l;
    Stdlib.Bytes.set_int32_le validation 8 2l;
    require_does_raise (fun () ->
      with_tokens
        ~train:"\x00\x00"
        ~validation:(Bytes.to_string validation)
        ~f:load_tokens);
    [%expect {| ("Unexpected FineWeb header" (file val.bin)) |}]
  ;;

  let%expect_test "reject incomplete tokens at load and padding IDs when sampled" =
    let train = "\x00\x00\x51\xc4" in
    require_does_raise (fun () -> with_tokens ~train ~validation:"a" ~f:load_tokens);
    [%expect
      {|
      ("Expected a nonempty uint16 token file"
        (file  val.bin)
        (bytes 1))
      |}];
    let t = with_tokens ~train ~validation:"\x00\x00" ~f:load_tokens in
    require_does_raise (fun () ->
      batch t ~split:`Train ~batch_size:1 ~context:1 ~seed:0 ~step:0);
    [%expect
      {|
      ("Token outside vocabulary"
        (split      Train)
        (pos        1)
        (id         50257)
        (vocabulary 50257))
      |}]
  ;;
end
