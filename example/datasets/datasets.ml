open! Core

(* Pass filenames as arguments, including when a custom cache path contains spaces.
   Inherit stderr so that a diagnostic cannot fill a pipe while we read stdout. *)
let run prog args =
  let process =
    Core_unix.create_process_with_fds
      ~prog
      ~args
      ~stdin:(Use_this Core_unix.stdin)
      ~stdout:Generate
      ~stderr:(Use_this Core_unix.stderr)
      ()
  in
  let input = Core_unix.in_channel_of_descr process.stdout in
  Exn.protect
    ~f:(fun () -> In_channel.input_all input)
    ~finally:(fun () ->
      In_channel.close input;
      match Core_unix.waitpid process.pid with
      | Ok () -> ()
      | Error error ->
        raise_s
          [%message
            "Dataset command failed"
              (prog : string)
              (args : string list)
              (error : Core_unix.Exit_or_signal.error)])
;;

let cache_dir () =
  let dir =
    match Sys.getenv "XDG_CACHE_HOME" with
    | Some dir when not (String.is_empty dir) -> dir
    | _ -> Filename.concat (Sys.getenv_exn "HOME") ".cache"
  in
  Filename.concat dir "fox"
;;

let sha256 path = run "sha256sum" [ "--zero"; "--"; path ] |> String.prefix _ 64

let cached_file ~path ~digest ~write =
  let exists path = Result.is_ok (Core_unix.access path [ `Exists ]) in
  if not (exists path && String.equal (sha256 path) digest)
  then (
    (* Concurrent readers can see only complete, verified files. *)
    let temp, fd = Core_unix.mkstemp (path ^ ".part-") in
    Core_unix.close fd;
    Exn.protect
      ~finally:(fun () -> if exists temp then Core_unix.unlink temp)
      ~f:(fun () ->
        write temp;
        let actual = sha256 temp in
        if not (String.equal actual digest)
        then
          raise_s
            [%message
              "Dataset SHA-256 mismatch"
                (path : string)
                (digest : string)
                (actual : string)];
        Core_unix.rename ~src:temp ~dst:path));
  path
;;

let fetch ~url ~digest ~name =
  let dir = cache_dir () in
  Core_unix.mkdir_p dir;
  let path = Filename.concat dir name in
  cached_file ~path ~digest ~write:(fun temp ->
    ignore
      (run
         "curl"
         [ "--disable"
         ; "--fail"
         ; "--silent"
         ; "--show-error"
         ; "--location"
         ; "--proto"
         ; "=https"
         ; "--retry"
         ; "2"
         ; "--max-time"
         ; "120"
         ; "--output"
         ; temp
         ; "--"
         ; url
         ]
       : string))
;;

let fineweb_train_shards = Iarray.length Fineweb_hashes.digests - 1

let fineweb_shard ~index =
  if index < 0 || index > fineweb_train_shards
  then
    raise_s [%message "Invalid FineWeb shard" (index : int) (fineweb_train_shards : int)];
  let split = if index = 0 then "val" else "train" in
  let name = sprintf "fineweb_%s_%06d.bin" split index in
  let revision = "889765ea1f903759787add96995d81171b632d0c" in
  let url =
    [%string
      "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/%{revision}/%{name}"]
  in
  fetch ~url ~digest:Fineweb_hashes.digests.:(index) ~name
;;

let shakespeare () =
  fetch
    ~name:"tinyshakespeare.txt"
    ~url:
      "https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt"
    ~digest:"86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
  |> In_channel.read_all
;;

let cora () =
  let read name digest =
    let url =
      [%string
        "https://raw.githubusercontent.com/tkipf/pygcn/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora/%{name}"]
    in
    fetch ~url ~digest ~name |> In_channel.read_all
  in
  let content =
    read "cora.content" "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee"
  in
  let cites =
    read "cora.cites" "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e"
  in
  ~content, ~cites
;;

type mnist =
  { train_images : string
  ; train_labels : string
  ; test_images : string
  ; test_labels : string
  }

let idx_payload ~count ~kind data =
  let header, bytes =
    match kind with
    | `Images -> [ 2051; count; 28; 28 ], count * 784
    | `Labels -> [ 2049; count ], count
  in
  let offset = 4 * List.length header in
  if String.length data <> offset + bytes
     || not
          (List.for_alli header ~f:(fun i value ->
             Stdlib.String.get_int32_be data (4 * i)
             |> Int32.to_int_exn
             |> Int.equal value))
  then invalid_arg "Invalid MNIST IDX dimensions or length";
  String.drop_prefix data offset
;;

let mnist () =
  let read count kind name digest =
    let url = [%string "https://storage.googleapis.com/cvdf-datasets/mnist/%{name}"] in
    let path = fetch ~url ~name ~digest in
    run "gzip" [ "-dc"; "--"; path ] |> idx_payload ~count ~kind
  in
  { train_images =
      read
        60_000
        `Images
        "train-images-idx3-ubyte.gz"
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"
  ; train_labels =
      read
        60_000
        `Labels
        "train-labels-idx1-ubyte.gz"
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
  ; test_images =
      read
        10_000
        `Images
        "t10k-images-idx3-ubyte.gz"
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
  ; test_labels =
      read
        10_000
        `Labels
        "t10k-labels-idx1-ubyte.gz"
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"
  }
;;

type digit =
  { label : int
  ; samples : float array
  ; validation : bool
  }

let recording stream pos name =
  let invalid () = raise_s [%message "Invalid spoken digit" (name : string)] in
  let label, index =
    match
      Filename.basename name
      |> String.chop_suffix_exn ~suffix:".wav"
      |> String.split ~on:'_'
    with
    | [ label; speaker; index ] when not (String.is_empty speaker) ->
      Int.of_string label, Int.of_string index
    | _ -> invalid ()
  in
  (* This release has a 16-byte PCM format chunk immediately followed by audio. *)
  let tag offset = String.sub stream ~pos:(pos + offset) ~len:4 in
  let u16 offset = Stdlib.String.get_uint16_le stream (pos + offset) in
  let u32 offset = Stdlib.String.get_int32_le stream (pos + offset) |> Int32.to_int_exn in
  if (not (Int.between label ~low:0 ~high:9 && Int.between index ~low:0 ~high:49))
     || pos + 44 > String.length stream
     || (not
           (String.equal (tag 0) "RIFF"
            && String.equal (tag 8) "WAVE"
            && String.equal (tag 12) "fmt "
            && String.equal (tag 36) "data"))
     || u32 16 <> 16
     || u16 20 <> 1
     || u16 22 <> 1
     || u32 24 <> 8000
     || u32 28 <> 16000
     || u16 32 <> 2
     || u16 34 <> 16
  then invalid ();
  let bytes = u32 40 in
  let start = pos + 44 in
  if bytes <= 0
     || bytes % 2 <> 0
     || start + bytes > String.length stream
     || u32 4 <> bytes + 36
  then invalid ();
  let samples =
    Array.init (bytes / 2) ~f:(fun i ->
      Float.of_int (Stdlib.String.get_int16_le stream (start + (2 * i))) /. 32768.)
  in
  start + bytes, { label; samples; validation = index < 5 }
;;

let digits () =
  let revision = "26eb9aaf76e81b692f806f9140c2d2777410d7a1" in
  let path =
    fetch
      ~name:"free-spoken-digit-dataset.tar.gz"
      ~url:
        [%string
          "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/tar.gz/%{revision}"]
      ~digest:"9a68686ad29274bd0affde81b244953e677c9d7048dfb8acaf1168d7758bafab"
  in
  (* Both tar commands traverse members in archive order. Read only recordings and never
     write archive paths to the filesystem. *)
  let dir = [%string "free-spoken-digit-dataset-%{revision}/recordings/"] in
  let names =
    run "tar" [ "-tzf"; path; dir ]
    |> String.split_lines
    |> List.filter ~f:(String.is_suffix ~suffix:".wav")
  in
  let stream = run "tar" [ "-xOzf"; path; dir ] in
  let consumed, digits = List.fold_map names ~init:0 ~f:(recording stream) in
  if consumed <> String.length stream || List.length digits <> 3000
  then invalid_arg "Incomplete Free Spoken Digit Dataset archive";
  digits
;;

let%expect_test "a corrupt download cannot replace a cache entry" =
  let open Expect_test_helpers_core in
  let dir = Core_unix.mkdtemp "cache with spaces" in
  let path = Filename.concat dir "data" in
  let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" in
  Out_channel.write_all path ~data:"stale";
  Exn.protect
    ~finally:(fun () ->
      Core_unix.unlink path;
      Core_unix.rmdir dir)
    ~f:(fun () ->
      let load write = cached_file ~path ~digest ~write |> In_channel.read_all in
      let rec sanitize (sexp : Sexp.t) =
        match sexp with
        | Atom s when String.equal s path -> Sexp.Atom "data"
        | Atom _ -> sexp
        | List xs -> List (List.map xs ~f:sanitize)
      in
      require_does_raise ~sanitize (fun () -> load (Out_channel.write_all ~data:"bad"));
      [%expect
        {|
        ("Dataset SHA-256 mismatch"
          (path data)
          (digest ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad)
          (actual 2f05d4b689d270cafb02285f35f44866f7dc8a2d368a3f9d1124373eeab31fb1))
        |}];
      let after_failure = In_channel.read_all path in
      let refreshed = load (Out_channel.write_all ~data:"abc") in
      let cached = load (fun _ -> failwith "expected cache hit") in
      print_s [%message (after_failure : string) (refreshed : string) (cached : string)];
      [%expect
        {|
        ((after_failure stale)
         (refreshed     abc)
         (cached        abc))
        |}])
;;

let%expect_test "IDX dimensions, counts, lengths and unsigned pixel bytes" =
  let open Expect_test_helpers_core in
  let labels = idx_payload ~count:2 ~kind:`Labels in
  let bytes = labels "\x00\x00\x08\x01\x00\x00\x00\x02\x09\x00" in
  print_s [%sexp (String.to_list bytes |> List.map ~f:Char.to_int : int list)];
  [%expect {| (9 0) |}];
  require_does_raise (fun () -> labels "\x00\x00\x08\x01\x00\x00\x00\x01\x09\x00");
  [%expect {| (Invalid_argument "Invalid MNIST IDX dimensions or length") |}];
  let images = idx_payload ~count:1 ~kind:`Images in
  let pixels = String.make 784 '\xff' in
  let header = "\x00\x00\x08\x03\x00\x00\x00\x01\x00\x00\x00\x1c\x00\x00\x00\x1c" in
  let decoded = images (header ^ pixels) in
  let length = String.length decoded in
  let all_pixels_255 = String.equal decoded pixels in
  print_s [%message (length : int) (all_pixels_255 : bool)];
  [%expect {|
    ((length         784)
     (all_pixels_255 true))
    |}];
  let wrong_width = String.drop_suffix header 1 ^ "\x1b" in
  require_does_raise (fun () -> images (wrong_width ^ pixels));
  [%expect {| (Invalid_argument "Invalid MNIST IDX dimensions or length") |}];
  require_does_raise (fun () -> images (header ^ String.drop_suffix pixels 1));
  [%expect {| (Invalid_argument "Invalid MNIST IDX dimensions or length") |}]
;;

let%expect_test "decode consecutive signed PCM recordings across the held-out boundary" =
  let open Expect_test_helpers_core in
  let wav =
    "RIFF\x2c\x00\x00\x00WAVEfmt \
     \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x08\x00\x00\x00\x00\x80\xff\xff\x00\x00\xff\x7f"
  in
  let stream = wav ^ wav in
  let pos, first = recording stream 0 "recordings/3_alex_4.wav" in
  let stop, second = recording stream pos "recordings/9_alex_5.wav" in
  print_s [%message (pos : int) (stop : int) ~length:(String.length stream : int)];
  List.iter [ first; second ] ~f:(fun { label; validation; samples } ->
    print_s [%message (label : int) (validation : bool) (samples : float array)]);
  [%expect
    {|
    ((pos    52)
     (stop   104)
     (length 104))
    ((label      3)
     (validation true)
     (samples (-1 -3.0517578125E-05 0 0.999969482421875)))
    ((label      9)
     (validation false)
     (samples (-1 -3.0517578125E-05 0 0.999969482421875)))
    |}];
  require_does_raise (fun () -> recording stream 0 "10_alex_0.wav");
  [%expect {| ("Invalid spoken digit" (name 10_alex_0.wav)) |}];
  require_does_raise (fun () -> recording (String.drop_suffix wav 1) 0 "3_alex_4.wav");
  [%expect {| ("Invalid spoken digit" (name 3_alex_4.wav)) |}];
  let wrong_rate =
    String.substr_replace_first wav ~pattern:"\x40\x1f" ~with_:"\x80\x3e"
  in
  require_does_raise (fun () -> recording wrong_rate 0 "3_alex_4.wav");
  [%expect {| ("Invalid spoken digit" (name 3_alex_4.wav)) |}]
;;
