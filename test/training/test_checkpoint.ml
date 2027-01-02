open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let with_file f =
  let dir = Filename_unix.temp_dir "training" ".ckpt" in
  Exn.protect
    ~f:(fun () -> f (Filename.concat dir "state.ckpt"))
    ~finally:(fun () ->
      List.iter (Sys_unix.ls_dir dir) ~f:(fun file ->
        Core_unix.unlink (Filename.concat dir file));
      Core_unix.rmdir dir)
;;

let rec sanitize ~path (sexp : Sexp.t) =
  match sexp with
  | Atom s when String.equal s path -> Sexp.Atom "state.ckpt"
  | Atom _ -> sexp
  | List xs -> List (List.map xs ~f:(sanitize ~path))
;;

module Fixture = struct
  type t =
    { score : Value.t [@shape []]
    ; id : Value.t [@shape []]
    ; loss : Value.t [@shape []]
    ; valid : Value.t [@shape [ 2 ]]
    }
  [@@deriving fox]
end

let%expect_test "check a checkpoint against a definition before allocating its leaves" =
  with_file (fun path ->
    Fox_checkpoint.save (module Value) ~path ~step:7 ~seed:42 (Value.of_f32 #1.5s);
    let read dims =
      let def = Value_tree.Def.leaf_of_shape { dims; type_ = T Float32 } in
      Fox_checkpoint.load_from_def (module Value) ~path ~def |> Or_error.ok_exn
    in
    let ~step, ~seed, ~state = read [::] in
    print_s [%message (step : int) (seed : int) (state : Value.t)];
    [%expect
      {|
      ((step 7)
       (seed 42)
       (state (Tensor 1.5 Float32)))
      |}];
    require_does_raise ~sanitize:(sanitize ~path) (fun () -> read [: 2 :]);
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       "Checkpoint field names, shapes or element types do not match the template")
      |}])
;;

let%expect_test "a decoder cannot silently drop checkpoint fields" =
  let module First = struct
    type t = Value.t

    let tree_of_t = Value.tree_of_t
    let t_of_tree tree = fst (Value.Tuple2.t_of_tree tree)
  end
  in
  with_file (fun path ->
    let pair = Value.of_float 1., Value.of_float 2. in
    Fox_checkpoint.save (module Value.Tuple2) ~path ~step:0 ~seed:0 pair;
    let def = Value.Tuple2.tree_of_t pair |> Value_tree.to_def in
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      Fox_checkpoint.load_from_def (module First) ~path ~def |> Or_error.ok_exn);
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       "Checkpoint decoder changed the expected tree")
      |}])
;;

let%expect_test "FOXCKPT1 header, named leaves, little-endian data and load errors" =
  with_file (fun path ->
    let like : Fixture.t =
      { score = Value.of_f32 #1.5s
      ; id = Value.of_i64 #0x0102_0304_0506_0708L
      ; loss = Value.of_f64 F64.pi
      ; valid = Value.of_tensor (Tensor.of_list Bool [ true; false ])
      }
    in
    Fox_checkpoint.save (module Fixture) ~path ~step:258 ~seed:(-2) like;
    let data = In_channel.read_all path in
    print_endline (String.Hexdump.to_string_hum data);
    [%expect
      {|
      00000000  46 4f 58 43 4b 50 54 31  02 01 00 00 00 00 00 00  |FOXCKPT1........|
      00000010  fe ff ff ff ff ff ff ff  28 4e 6f 64 65 28 28 69  |........(Node((i|
      00000020  64 28 4c 65 61 66 28 28  64 69 6d 73 28 29 29 28  |d(Leaf((dims())(|
      00000030  74 79 70 65 5f 20 49 6e  74 36 34 29 29 29 29 28  |type_ Int64))))(|
      00000040  6c 6f 73 73 28 4c 65 61  66 28 28 64 69 6d 73 28  |loss(Leaf((dims(|
      00000050  29 29 28 74 79 70 65 5f  20 46 6c 6f 61 74 29 29  |))(type_ Float))|
      00000060  29 29 28 73 63 6f 72 65  28 4c 65 61 66 28 28 64  |))(score(Leaf((d|
      00000070  69 6d 73 28 29 29 28 74  79 70 65 5f 20 46 6c 6f  |ims())(type_ Flo|
      00000080  61 74 33 32 29 29 29 29  28 76 61 6c 69 64 28 4c  |at32))))(valid(L|
      00000090  65 61 66 28 28 64 69 6d  73 28 32 29 29 28 74 79  |eaf((dims(2))(ty|
      000000a0  70 65 5f 20 42 6f 6f 6c  29 29 29 29 29 29 0a 08  |pe_ Bool))))))..|
      000000b0  07 06 05 04 03 02 01 18  2d 44 54 fb 21 09 40 00  |........-DT.!.@.|
      000000c0  00 c0 3f 01 00                                    |..?..|
      |}];
    let report bytes =
      Out_channel.write_all path ~data:bytes;
      require_does_raise ~sanitize:(sanitize ~path) (fun () ->
        Fox_checkpoint.load_exn (module Fixture) ~path ~like)
    in
    report (String.drop_suffix data 1);
    [%expect {| ((Fox_checkpoint.load (path state.ckpt)) "Truncated tensor payload") |}];
    report "garbage";
    [%expect {| ((Fox_checkpoint.load (path state.ckpt)) "Not a Fox checkpoint") |}];
    report ("FOXCKPT2" ^ String.drop_prefix data 8);
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       ("Unsupported checkpoint version"
         (actual   2)
         (expected 1)))
      |}];
    report (String.drop_suffix data 1 ^ "\002");
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       ("Invalid Boolean payload"
         (index 1)
         (byte  2)))
      |}];
    report (String.prefix data 8 ^ String.make 8 '\255' ^ String.drop_prefix data 16);
    [%expect
      {|
      ((Fox_checkpoint.load        (path state.ckpt))
       ("Negative checkpoint step" (step -1)))
      |}];
    report (String.substr_replace_all data ~pattern:"valid" ~with_:"mask");
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       "Checkpoint field names, shapes or element types do not match the template")
      |}];
    report (data ^ "!");
    [%expect
      {| ((Fox_checkpoint.load (path state.ckpt)) "Trailing data after checkpoint") |}])
;;

let%expect_test "a restored AdamW state gives the same next update" =
  let module Optim = Fox_optim.Make (Value) in
  let update state step =
    let learning_rate = Value.of_f32 #0.01s in
    let gradients = Fox_random.normal ~type_:Float32 ~dims:[::] (Fox_random.key step) in
    let corrections = Optim.corrections ~type_:Float32 ~step () in
    eval ~f:(fun () ->
      (Optim.adamw ~weight_decay:0.1 () [@fox])
        ~learning_rate
        ~gradients
        ~corrections
        state)
  in
  let state = update (Optim.init (Value.of_f32 #2.s)) 1 in
  with_file (fun path ->
    Fox_checkpoint.save (module Optim.State) ~path ~step:1 ~seed:42 state;
    let like = Optim.init (Value.of_f32 #0.s) in
    let ~step, ~seed, ~state:resumed =
      Fox_checkpoint.load_exn (module Optim.State) ~path ~like
    in
    print_s [%message (step : int) (seed : int)];
    [%expect {|
      ((step 1)
       (seed 42))
      |}];
    let bits v = Value.to_f32_exn v |> F32.box |> Float32.to_bits in
    let next s =
      let ~params:w, ~first_moment:m, ~second_moment:v = update s (step + 1) in
      bits w, bits m, bits v
    in
    require ([%equal: int32 * int32 * int32] (next state) (next resumed)))
;;

let%test_unit "large payloads preserve Int64 and Bool across chunk boundaries" =
  let size = 65537 in
  let flags = Tensor.init Bool ~dims:[: size :] ~f:(fun i -> i.:(0) % 3 = 0) in
  let ids =
    Tensor.init Int64 ~dims:[: size :] ~f:(fun i -> Int64.(max_value - of_int i.:(0)))
  in
  let like = Value.of_tensor flags, Value.of_tensor ids in
  with_file (fun path ->
    Fox_checkpoint.save (module Value.Tuple2) ~path ~step:123 ~seed:(-10) like;
    let ~state:(out_flags, out_ids), .. =
      Fox_checkpoint.load_exn (module Value.Tuple2) ~path ~like
    in
    assert (Tensor.allclose flags (Value.to_tensor_exn out_flags));
    assert (Tensor.allclose ids (Value.to_tensor_exn out_ids)))
;;

let%test_unit "chunked Float and Float32 tensors preserve special values bit for bit" =
  let dims = [: 16385 :] in
  let f64 =
    Tensor.Typed.init Float ~dims ~f:(fun i ->
      match i.:(0) with
      | 8191 -> Float.infinity
      | 8192 -> Float.neg_infinity
      | 16384 -> Int64.float_of_bits 0x7ff8_0000_0000_0123L
      | n -> Float.of_int n)
  in
  let f32 =
    Tensor.Typed.init Float32 ~dims ~f:(fun i ->
      match i.:(0) with
      | 16382 -> Float32.infinity
      | 16383 -> Float32.neg_infinity
      | 16384 -> Float32.of_bits 0x7fc0_0123l
      | n -> Float32.of_int n)
  in
  with_file (fun path ->
    let like = Value.of_typed_tensor f64, Value.of_typed_tensor f32 in
    Fox_checkpoint.save (module Value.Tuple2) ~path ~step:0 ~seed:0 like;
    let ~state:(a, b), .. = Fox_checkpoint.load_exn (module Value.Tuple2) ~path ~like in
    let out64 = Value.to_typed_tensor_exn Float a in
    let out32 = Value.to_typed_tensor_exn Float32 b in
    Tensor.Typed.iteri f64 ~f:(fun i x ->
      [%test_eq: int64]
        (Int64.bits_of_float x)
        (Int64.bits_of_float (Tensor.Typed.get out64 i)));
    Tensor.Typed.iteri f32 ~f:(fun i x ->
      [%test_eq: int32] (Float32.to_bits x) (Float32.to_bits (Tensor.Typed.get out32 i))))
;;

let%expect_test "a short, complete tree is a mismatch even with a much larger template" =
  with_file (fun path ->
    let like = Value.of_tensor (Tensor.zeros ~dims:[: 0; 2 :]) in
    Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 like;
    let ~state, .. = Fox_checkpoint.load_exn (module Value) ~path ~like in
    print_s [%sexp (Value.dims state : int iarray)];
    [%expect {| (0 2) |}];
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      Fox_checkpoint.load_exn (module Value.Tuple2) ~path ~like:(like, like));
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       "Checkpoint field names, shapes or element types do not match the template")
      |}])
;;

let%expect_test "new files respect the umask and replacements preserve permissions" =
  let show ~umask =
    with_file (fun path ->
      let save () =
        Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 (Value.of_float 0.)
      in
      let previous = Core_unix.umask umask in
      Exn.protect
        ~finally:(fun () -> ignore (Core_unix.umask previous : int))
        ~f:(fun () ->
          save ();
          let created = (Core_unix.stat path).st_perm in
          Core_unix.chmod path ~perm:0o666;
          save ();
          printf
            "umask %03o, new %03o, replaced %03o\n"
            umask
            created
            (Core_unix.stat path).st_perm))
  in
  show ~umask:0o002;
  [%expect {| umask 002, new 664, replaced 666 |}];
  show ~umask:0o022;
  [%expect {| umask 022, new 644, replaced 666 |}]
;;

let%expect_test "a directory destination fails before downloading any weights" =
  with_file (fun file ->
    let path = Filename.dirname file in
    let backend =
      Value.Private.Backend.create
        ~shape:(fun () -> Value.shape (Value.of_float 0.))
        ~download:(fun () -> failwith "unnecessary download")
    in
    let value = Value.Private.of_buffer backend () in
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 value));
  [%expect {| ("Output path is a directory" (path state.ckpt)) |}]
;;

let%expect_test "a missing temporary file does not mask an earlier download failure" =
  with_file (fun path ->
    let dir = Filename.dirname path in
    let backend =
      Value.Private.Backend.create
        ~shape:(fun () -> Value.shape (Value.of_float 0.))
        ~download:(fun () ->
          let tmp = Sys_unix.ls_dir dir |> List.hd_exn in
          Core_unix.unlink (Filename.concat dir tmp);
          failwith "download failed")
    in
    let value = Value.Private.of_buffer backend () in
    require_does_raise (fun () ->
      Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 value));
  [%expect {| (Failure "download failed") |}]
;;

let%expect_test "failed saves leave the previous file intact without temporary files" =
  with_file (fun path ->
    let like = Value.of_float (-0.) in
    let device = Fox_jit.device_put like in
    let save v = Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 v in
    save device;
    Fox_jit.release device;
    require_does_raise (fun () -> save device);
    [%expect {| (Invalid_argument "Fox: device value has been released") |}];
    print_s [%sexp (Sys_unix.ls_dir (Filename.dirname path) : string list)];
    [%expect {| (state.ckpt) |}];
    let load like = Fox_checkpoint.load_exn (module Value) ~path ~like in
    let ~state:actual, .. = load like in
    printf "saved bits: 0x%016Lx\n" (Int64.bits_of_float (Value.to_float_exn actual));
    [%expect {| saved bits: 0x8000000000000000 |}];
    require_does_raise ~sanitize:(sanitize ~path) (fun () -> load (Value.of_f32 #0.s));
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       "Checkpoint field names, shapes or element types do not match the template")
      |}];
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      load (Value.of_tensor (Tensor.zeros ~dims:[: 1 :])));
    [%expect
      {|
      ((Fox_checkpoint.load (path state.ckpt))
       "Checkpoint field names, shapes or element types do not match the template")
      |}])
;;

let%expect_test "bfloat16 checkpoints preserve NaN payloads, optimizer requires master \
                 weights"
  =
  let weight = Value.of_bfloat16 (Bfloat16.of_bits_exn 0xffc1) in
  with_file (fun path ->
    Fox_checkpoint.save (module Value) ~path ~step:0 ~seed:0 weight;
    let ~state:result, .. = Fox_checkpoint.load_exn (module Value) ~path ~like:weight in
    printf "0x%04x\n" (Bfloat16.to_bits (Value.to_bfloat16_exn result)));
  [%expect {| 0xffc1 |}];
  let module Optim = Fox_optim.Make (Value) in
  require_does_raise (fun () -> Optim.init weight);
  [%expect
    {|
    (Invalid_argument
     "Fox_optim: keep master parameters in Float32 and cast inside the forward pass")
    |}]
;;
