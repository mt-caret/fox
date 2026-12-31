open! Core
open! Ox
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
    Core_unix.with_file (Filename.concat directory file) ~mode:[ O_RDONLY ] ~f:(fun fd ->
      let bytes = (Core_unix.fstat fd).st_size |> Int64.to_int_exn in
      if bytes = 0 || bytes % 2 <> 0
      then
        raise_s
          [%message "Expected a nonempty uint16 token file" (file : string) (bytes : int)];
      let data = Bigstring_unix.map_file ~shared:false fd bytes in
      (* The benchmark makes a separate copy for llm.c. Its 1 KiB header would shift the
         sampler by 512 tokens even when a draw never hits the header. *)
      if bytes >= 1024
         && Bigstring.get_int32_le data ~pos:0 = 20_240_520
         && Bigstring.get_int32_le data ~pos:4 = 1
         && Bigstring.get_int32_le data ~pos:8 = (bytes - 1024) / 2
      then
        raise_s
          [%message
            "Found an llm.c header. Use the original nanoGPT tokens" (file : string)];
      data)
  in
  let train = map "train.bin" in
  let validation = map "val.bin" in
  { train = [: train :]; validation = [: validation :]; vocabulary = 50_304 }
;;

let payload ~index data =
  let bytes = Bigstring.length data in
  if bytes <= 1024
     || bytes % 2 <> 0
     || Bigstring.get_int32_le data ~pos:0 <> 20_240_520
     || Bigstring.get_int32_le data ~pos:4 <> 1
     || Bigstring.get_int32_le data ~pos:8 <> (bytes - 1024) / 2
  then raise_s [%message "Invalid FineWeb shard header" (index : int) (bytes : int)];
  Bigstring.sub_shared data ~pos:1024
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
    Core_unix.with_file path ~mode:[ O_RDONLY ] ~f:(fun fd ->
      let bytes = (Core_unix.fstat fd).st_size |> Int64.to_int_exn in
      let shard = payload ~index (Bigstring_unix.map_file ~shared:false fd bytes) in
      if index < D.fineweb_train_shards && Bigstring.length shard <> 200_000_000
      then raise_s [%message "Unexpected FineWeb shard size" (index : int) (bytes : int)];
      shard)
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
  let shards = tokens t split in
  let last = Iarray.length shards - 1 in
  ((last * Bigstring.length shards.:(0)) + Bigstring.length shards.:(last)) / 2
;;

let capacity data ~targets =
  (* Upstream advances to the next file when pos + targets + 1 >= length. *)
  Int.max 0 ((Bigstring.length data / 2) - 2) / targets
;;

let training_shard t ~targets_per_update ~update =
  if targets_per_update <= 0 || update < 0
  then
    raise_s [%message "Invalid training update" (targets_per_update : int) (update : int)];
  let rec find i remaining =
    if i >= Iarray.length t.train
    then raise_s [%message "Too few training shards for whole updates" (update : int)];
    let data = t.train.:(i) in
    let available = capacity data ~targets:targets_per_update in
    if remaining < available
    then { t with train = [: data :] }, remaining
    else find (i + 1) (remaining - available)
  in
  find 0 update
;;

let training_plan t ~targets_per_microbatch ~counts =
  if targets_per_microbatch <= 0
  then invalid_arg "Expected a positive number of targets per microbatch";
  let shards = Iarray.map t.train ~f:(fun data -> { t with train = [: data :] }) in
  let shard = ref 0 in
  let next = ref 0 in
  Iarray.mapi counts ~f:(fun update count ->
    if count <= 0
    then raise_s [%message "Invalid accumulation" (update : int) (count : int)];
    let rec take () =
      if !shard = Iarray.length shards
      then raise_s [%message "Too few training shards for whole updates" (update : int)];
      let available = capacity t.train.:(!shard) ~targets:targets_per_microbatch in
      if count <= available - !next
      then (
        let step = !next in
        next := step + count;
        ~data:shards.:(!shard), ~step)
      else (
        Int.incr shard;
        next := 0;
        take ())
    in
    take ())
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
  if replicas < 1 || replica < 0 || replica >= replicas || batch_size % replicas <> 0
  then
    raise_s
      [%message
        "Expected equal nonempty nanoGPT shards"
          (batch_size : int)
          (replicas : int)
          (replica : int)];
  let local_size = batch_size / replicas in
  if count < 1 || count > Int.max_value / local_size / (context + 1)
  then raise_s [%message "Invalid number of nanoGPT batches" (count : int)];
  if step > Int.max_value - (count - 1)
  then raise_s [%message "nanoGPT batch index overflow" (step : int) (count : int)];
  let draw_batch index =
    let rng = Splittable_random.of_int seed in
    let rng =
      match split with
      | `Train -> rng
      | `Validation -> Splittable_random.split rng
    in
    Splittable_random.perturb rng (step + index);
    (* Consume exactly the same draws as the unsharded sampler. Only the local windows
       need to touch the token file. *)
    let draw () = Splittable_random.int rng ~lo:0 ~hi:(n - context - 1) in
    for _ = 1 to replica * local_size do
      ignore (draw () : int)
    done;
    draw
  in
  let draw =
    if sequential
    then (
      (* No wraparound or partial final batches. Count predictions, leaving the final
         source token available as a next-token target. *)
      let available = (n - 1) / context / batch_size in
      if step < 0 || step > available - count
      then
        raise_s
          [%message
            "Sequential nanoGPT batch outside the stream"
              (split : [ `Train | `Validation ])
              (step : int)
              (count : int)
              (available : int)];
      fun ~row ->
        let batch = step + (row / local_size) in
        let within = (replica * local_size) + (row % local_size) in
        ((batch * batch_size) + within) * context)
    else if count = 1
    then (
      let draw = draw_batch 0 in
      fun ~row:_ -> draw ())
    else (
      let draws = Iarray.init count ~f:draw_batch in
      fun ~row -> draws.:(row / local_size) ())
  in
  let shards = tokens t split in
  let stride = Bigstring.length shards.:(0) / 2 in
  let width = context + 1 in
  (* Fill contiguous rows directly so that decoding a token needs no division or
     remainder. *)
  Tensor.Typed.I64.init_rows ~rows:(count * local_size) ~columns:width ~f:(fun ~row ->
    let start = draw ~row in
    let index = start / stride in
    let offset = start % stride in
    let data = shards.:(index) in
    fun ~column ->
      let local = offset + column in
      let id =
        if local < stride
        then Bigstring.get_uint16_le data ~pos:(2 * local)
        else (
          (* A row can span a shard boundary. Continue at the next payload, skipping its
             header without dropping or duplicating a target. *)
          let pos = start + column in
          Bigstring.get_uint16_le shards.:(pos / stride) ~pos:(2 * (pos % stride)))
      in
      if id > 50_256
      then (
        let pos = start + column in
        raise_s
          [%message
            "Invalid GPT-2 token"
              (split : [ `Train | `Validation ])
              (pos : int)
              (id : int)]);
      I64.of_int id)
  |> Value.of_typed_tensor
;;

module%test _ = struct
  open! Expect_test_helpers_core

  let%expect_test "one continuous stream across headers and a short final shard" =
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
    let train = [: shard 1 [ 1; 2; 3; 4 ]; shard 2 [ 5; 6; 7; 8 ]; shard 3 [ 9; 10 ] :] in
    let t =
      { train; validation = [: shard 0 [ 11; 12; 13; 14 ] :]; vocabulary = 50_304 }
    in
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
    let first_window update =
      let data, step = training_shard t ~targets_per_update:2 ~update in
      batch ~sequential:true data ~split:`Train ~batch_size:1 ~context:2 ~seed:0 ~step
      |> Value.to_tensor_exn
    in
    print_s [%sexp (first_window 0 : Tensor.t)];
    [%expect {| ((1 2 3)) |}];
    print_s [%sexp (first_window 1 : Tensor.t)];
    [%expect {| ((5 6 7)) |}];
    let plan = training_plan t ~targets_per_microbatch:1 ~counts:[: 1; 2 :] in
    let sample i ~count =
      let ~data, ~step = plan.:(i) in
      let rows =
        batch
          ~count
          ~sequential:true
          data
          ~split:`Train
          ~batch_size:1
          ~context:1
          ~seed:0
          ~step
        |> Value.to_tensor_exn
      in
      print_s [%sexp (rows : Tensor.t)]
    in
    sample 0 ~count:1;
    [%expect {| ((1 2)) |}];
    sample 1 ~count:2;
    [%expect {|
      ((5 6)
       (6 7))
      |}];
    require_does_raise (fun () -> first_window 2);
    [%expect {| ("Too few training shards for whole updates" (update 2)) |}];
    require_does_raise (fun () -> payload ~index:2 (Bigstring.create 14));
    [%expect
      {|
      ("Invalid FineWeb shard header"
        (index 2)
        (bytes 14))
      |}]
  ;;

  let%expect_test "changing validation context keeps targets 1 through 16 in order" =
    let t = of_text (String.concat (List.init 10 ~f:(fun _ -> "abcdefghijklmnopq"))) in
    let show ~context =
      for step = 0 to 1 do
        for replica = 0 to 1 do
          let rows =
            batch
              ~sequential:true
              ~replicas:2
              ~replica
              t
              ~split:`Validation
              ~batch_size:(8 / context)
              ~context
              ~seed:0
              ~step
            |> Value.to_tensor_exn
          in
          print_s [%sexp (rows : Tensor.t)]
        done
      done
    in
    show ~context:2;
    [%expect
      {|
      ((0 1 2)
       (2 3 4))
      ((4 5 6)
       (6 7 8))
      ((8  9  10)
       (10 11 12))
      ((12 13 14)
       (14 15 16))
      |}];
    show ~context:4;
    [%expect
      {|
      ((0 1 2 3 4))
      ((4 5 6 7 8))
      ((8 9 10 11 12))
      ((12 13 14 15 16))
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
      ("Sequential nanoGPT batch outside the stream"
       (split     Train)
       (step      2)
       (count     2)
       (available 3))
      |}]
  ;;

  let%expect_test "adjacent rows in each local pair share their next-token boundary" =
    let rows =
      batch
        ~sequential:true
        ~replicas:2
        ~replica:1
        ~count:2
        (of_text "abcdefghijklmnopqrstuvwxyz")
        ~split:`Train
        ~batch_size:4
        ~context:2
        ~seed:7
        ~step:0
      |> Value.to_tensor_exn
    in
    print_s [%sexp (rows : Tensor.t)];
    [%expect
      {|
      ((4  5  6)
       (6  7  8)
       (12 13 14)
       (14 15 16))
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
      ("Expected equal nonempty nanoGPT shards"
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
        ("Invalid nanoGPT batch"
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
    [%expect
      {|
      ("Found an llm.c header. Use the original nanoGPT tokens" (file val.bin))
      |}]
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
      ("Invalid GPT-2 token"
        (split Train)
        (pos   1)
        (id    50257))
      |}]
  ;;
end
