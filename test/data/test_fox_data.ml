open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let tokens ?(header = false) ~first count =
  let offset = if header then 1024 else 0 in
  let data = Bigstring.create (offset + (2 * count)) in
  if header
  then (
    Bigstring.set_int32_le_exn data ~pos:0 20_240_520;
    Bigstring.set_int32_le_exn data ~pos:4 1;
    Bigstring.set_int32_le_exn data ~pos:8 count);
  for i = 0 to count - 1 do
    Bigstring.set_uint16_le_exn data ~pos:(offset + (2 * i)) (first + i)
  done;
  data
;;

let with_file ~f =
  let path = Filename_unix.temp_file "fox_data" ".bin" in
  Exn.protect ~f:(fun () -> f path) ~finally:(fun () -> Core_unix.unlink path)
;;

let map format data =
  with_file ~f:(fun path ->
    Out_channel.write_all path ~data:(Bigstring.to_string data);
    Fox_data.map_file ~format path |> Or_error.ok_exn)
;;

let show batch =
  let { Fox_data.step; next_step; windows } = batch in
  let rows = Value.to_tensor_exn windows in
  print_s [%message (step : int) (next_step : int) (rows : Tensor.t)]
;;

let%expect_test "unequal mapped shards, two boundaries in one row and a partial tail" =
  let shards =
    [: map Uint16_le (tokens ~first:0 1)
     ; map Fineweb (tokens ~header:true ~first:1 2)
     ; map Fineweb (tokens ~header:true ~first:3 12)
    :]
  in
  let reader ~replicas ~replica =
    Fox_data.create_exn
      ~batch_size:2
      ~context:3
      ~replicas
      ~replica
      ~order:Sequential
      ~split:`Train
      shards
  in
  let all = reader ~replicas:1 ~replica:0 in
  print_s [%message (Fox_data.steps all : int option) (Fox_data.batch_bytes all : int)];
  [%expect {| (("Fox_data.steps all" (2)) ("Fox_data.batch_bytes all" 64)) |}];
  show (Fox_data.read_exn all ~step:0 ~count:2);
  [%expect
    {|
    ((step      0)
     (next_step 2)
     (rows (
       (0 1  2  3)
       (3 4  5  6)
       (6 7  8  9)
       (9 10 11 12))))
    |}];
  show (Fox_data.read_exn (reader ~replicas:2 ~replica:1) ~step:0 ~count:2);
  [%expect
    {|
    ((step      0)
     (next_step 2)
     (rows (
       (3 4  5  6)
       (9 10 11 12))))
    |}];
  require_does_raise (fun () -> Fox_data.read_exn all ~step:1 ~count:2);
  [%expect
    {|
    ("Sequential batch outside the stream"
      (split     Train)
      (step      1)
      (count     2)
      (available 2))
    |}]
;;

let seeded ~split ~replicas ~replica ~seed =
  Fox_data.create_exn
    ~batch_size:4
    ~context:2
    ~replicas
    ~replica
    ~order:(Random { seed })
    ~split
    [: tokens ~first:0 4; tokens ~first:4 29 :]
;;

let%expect_test "resume from a consumed checkpoint after repartitioning random rows" =
  let seed = 1337 in
  let all = seeded ~split:`Train ~replicas:1 ~replica:0 ~seed in
  let first = Fox_data.read_exn all ~step:0 ~count:2 in
  show (Fox_data.read_exn all ~step:2 ~count:2);
  [%expect
    {|
    ((step      2)
     (next_step 4)
     (rows (
       (6  7  8)
       (13 14 15)
       (0  1  2)
       (15 16 17)
       (27 28 29)
       (8  9  10)
       (4  5  6)
       (23 24 25))))
    |}];
  (* Reading ahead never moves the restart cursor. *)
  ignore (Fox_data.read_exn all ~step:4 : Fox_data.batch);
  let ~step, ~seed, ~state =
    with_file ~f:(fun path ->
      let weight = Value.of_float 1.5 in
      Fox_checkpoint.save (module Value) ~path ~step:first.next_step ~seed weight;
      Fox_checkpoint.load_exn (module Value) ~path ~like:weight)
  in
  print_s [%message (step : int) (seed : int) (state : Value.t)];
  [%expect {|
    ((step 2)
     (seed 1337)
     (state (Tensor 1.5 Float)))
    |}];
  let resumed ~replica = seeded ~split:`Train ~replicas:2 ~replica ~seed in
  show (Fox_data.read_exn (resumed ~replica:0) ~step ~count:2);
  [%expect
    {|
    ((step      2)
     (next_step 4)
     (rows (
       (6  7  8)
       (13 14 15)
       (27 28 29)
       (8  9  10))))
    |}];
  show (Fox_data.read_exn (resumed ~replica:1) ~step);
  [%expect
    {|
    ((step      2)
     (next_step 3)
     (rows (
       (0  1  2)
       (15 16 17))))
    |}];
  show (Fox_data.read_exn (resumed ~replica:1) ~step:(step + 1));
  [%expect
    {|
    ((step      3)
     (next_step 4)
     (rows (
       (4  5  6)
       (23 24 25))))
    |}];
  let validation = seeded ~split:`Validation ~replicas:1 ~replica:0 ~seed in
  show (Fox_data.read_exn validation ~step);
  [%expect
    {|
    ((step      2)
     (next_step 3)
     (rows (
       (6  7  8)
       (2  3  4)
       (14 15 16)
       (4  5  6))))
    |}]
;;

let%expect_test "format mismatch and corrupt header count fail before sampling" =
  let file = "shard.bin" in
  let data = tokens ~header:true ~first:0 3 in
  require_does_raise (fun () -> Fox_data.payload_exn ~format:Uint16_le ~file data);
  [%expect {| ("Unexpected FineWeb header" (file shard.bin)) |}];
  Bigstring.set_int32_le_exn data ~pos:8 4;
  require_does_raise (fun () -> Fox_data.payload_exn ~format:Fineweb ~file data);
  [%expect
    {|
    ("Invalid FineWeb shard header"
      (file  shard.bin)
      (bytes 1030))
    |}];
  require_does_raise (fun () ->
    Fox_data.payload_exn ~format:Uint16_le ~file (Bigstring.create 3));
  [%expect
    {|
    ("Expected a nonempty uint16 token file"
      (file  shard.bin)
      (bytes 3))
    |}]
;;

let%expect_test "validate sampled IDs through the final target" =
  let reader =
    Fox_data.create_exn
      ~vocabulary:4
      ~order:Sequential
      ~split:`Train
      ~batch_size:1
      ~context:2
      [: tokens ~first:0 5 :]
  in
  show (Fox_data.read_exn reader ~step:0);
  [%expect {|
    ((step      0)
     (next_step 1)
     (rows ((0 1 2))))
    |}];
  require_does_raise (fun () -> Fox_data.read_exn reader ~step:1);
  [%expect
    {|
    ("Token outside vocabulary"
      (split      Train)
      (pos        4)
      (id         4)
      (vocabulary 4))
    |}]
;;

let%expect_test "reject partial replica slices and unrepresentable cursors or payloads" =
  let reader ~replicas ~replica = seeded ~split:`Train ~replicas ~replica ~seed:0 in
  require_does_raise (fun () -> reader ~replicas:3 ~replica:0);
  [%expect
    {|
    ("Expected equal nonempty replica slices"
      (batch_size 4)
      (replicas   3)
      (replica    0))
    |}];
  require_does_raise (fun () -> reader ~replicas:0 ~replica:0);
  [%expect
    {|
    ("Expected equal nonempty replica slices"
      (batch_size 4)
      (replicas   0)
      (replica    0))
    |}];
  let t = reader ~replicas:1 ~replica:0 in
  require_does_raise (fun () -> Fox_data.read_exn t ~step:(-1));
  [%expect {|
    ("Invalid batch range"
      (step  -1)
      (count 1))
    |}];
  require_does_raise (fun () -> Fox_data.read_exn t ~step:Int.max_value);
  [%expect
    {|
    ("Invalid batch range"
      (step  4611686018427387903)
      (count 1))
    |}];
  require_does_raise (fun () -> Fox_data.read_exn t ~step:0 ~count:Int.max_value);
  [%expect
    {|
    ("Invalid batch range"
      (step  0)
      (count 4611686018427387903))
    |}]
;;
