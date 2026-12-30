open! Core
open! Ox
open! Fox_core

(* PyTorch's CPU RandomSampler uses MT19937 and torch.randint. At 2^28 possible starts,
   randint switches from one 32-bit draw to two. ClimbMix crosses that boundary, so both
   the word order and the resume offset matter. *)
module Sampler = struct
  let words = 624

  let draw ~seed ~replica ~starts ~skip =
    if starts <= 0 || skip < 0 || skip > Int.max_value / 2 || replica < 0
    then
      raise_s
        [%message "Invalid window sampler" (starts : int) (skip : int) (replica : int)];
    let state = Array.create ~len:words 0 in
    state.(0) <- (seed + (replica * 2_097_593)) land 0xffff_ffff;
    for i = 1 to words - 1 do
      let x = state.(i - 1) in
      state.(i) <- ((1_812_433_253 * (x lxor (x lsr 30))) + i) land 0xffff_ffff
    done;
    let twist () =
      for i = 0 to words - 1 do
        let high = state.(i) land 0x8000_0000 in
        let low = state.((i + 1) % words) land 0x7fff_ffff in
        let mixed = (high lor low) lsr 1 in
        let mask = if low land 1 = 0 then 0 else 0x9908_b0df in
        state.(i) <- state.((i + 397) % words) lxor mixed lxor mask
      done
    in
    let wide = starts >= 1 lsl 28 in
    let skipped_words = if wide then 2 * skip else skip in
    for _ = 0 to skipped_words / words do
      twist ()
    done;
    let position = ref (skipped_words % words) in
    let next () =
      if !position = words
      then (
        twist ();
        position := 0);
      let x = state.(!position) in
      Int.incr position;
      let x = x lxor (x lsr 11) in
      let x = x lxor ((x lsl 7) land 0x9d2c_5680) in
      let x = x lxor ((x lsl 15) land 0xefc6_0000) in
      x lxor (x lsr 18)
    in
    match wide with
    | false -> fun () -> next () % starts
    | true ->
      let bound = Int64.of_int starts in
      fun () ->
        let high = Int64.shift_left (Int64.of_int (next ())) 32 in
        let low = Int64.of_int (next ()) in
        Stdlib.Int64.unsigned_rem (Int64.bit_or high low) bound |> Int64.to_int_exn
  ;;
end

type t =
  { train : Bigstring.t
  ; validation : Bigstring.t
  ; vocabulary : int
  }

let vocabulary t = t.vocabulary

let tokens t = function
  | `Train -> t.train
  | `Validation -> t.validation
;;

let length t ~split = Bigstring.length (tokens t split) / 2

let load ~directory =
  let map file =
    Core_unix.with_file (Filename.concat directory file) ~mode:[ O_RDONLY ] ~f:(fun fd ->
      let bytes = (Core_unix.fstat fd).st_size |> Int64.to_int_exn in
      if bytes = 0 || bytes % 2 <> 0
      then
        raise_s
          [%message "Expected a nonempty uint16 stream" (file : string) (bytes : int)];
      Bigstring_unix.map_file ~shared:false fd bytes)
  in
  { train = map "train.bin"; validation = map "val.bin"; vocabulary = 32_000 }
;;

let synthetic ~vocabulary =
  if vocabulary <= 0 then invalid_arg "CloverLM: expected a positive vocabulary";
  let data offset =
    let stream = Bigstring.create 32_768 in
    for i = 0 to (Bigstring.length stream / 2) - 1 do
      Bigstring.set_uint16_le_exn
        stream
        ~pos:(2 * i)
        ((i + offset) % Int.min vocabulary 32)
    done;
    stream
  in
  { train = data 0; validation = data 17; vocabulary }
;;

let sampler t ~split ~context ~replica ~seed ~skip =
  let data = tokens t split in
  let length = length t ~split in
  if context <= 0 || context >= length
  then
    raise_s
      [%message
        "CloverLM needs a full window and one target token"
          (context : int)
          (length : int)
          (split : [ `Train | `Validation ])];
  let draw = Sampler.draw ~seed ~replica ~starts:(length - context) ~skip in
  fun ~batch_size ->
    if batch_size <= 0 || batch_size > Int.max_value / (context + 1)
    then invalid_arg "CloverLM: invalid batch size";
    Tensor.Typed.I64.init_rows ~rows:batch_size ~columns:(context + 1) ~f:(fun ~row:_ ->
      let start = draw () in
      fun ~column ->
        let position = start + column in
        let id = Bigstring.get_uint16_le data ~pos:(2 * position) in
        if id >= t.vocabulary
        then
          raise_s
            [%message
              "Invalid TokenMonster ID"
                (split : [ `Train | `Validation ])
                (position : int)
                (id : int)];
        I64.of_int id)
    |> Value.of_typed_tensor
;;

module%test _ = struct
  open! Expect_test_helpers_core

  let%expect_test "torch.randint windows use both 32- and 64-bit draws, including after \
                   resume"
    =
    let show ~starts ~replica ~skip =
      let draw = Sampler.draw ~seed:654356 ~starts ~replica ~skip in
      print_s [%sexp (Iarray.init 4 ~f:(fun _ -> draw ()) : int iarray)]
    in
    show ~starts:91 ~replica:0 ~skip:0;
    [%expect {| (86 47 85 77) |}];
    show ~starts:((1 lsl 28) - 1) ~replica:0 ~skip:10_000;
    [%expect {| (169580549 196895820 67733545 241187100) |}];
    show ~starts:(1 lsl 28) ~replica:0 ~skip:0;
    [%expect {| (69220605 58435636 66244312 179983759) |}];
    show ~starts:310_000_000_000 ~replica:1 ~skip:10_000;
    [%expect {| (10725944524 297157580738 289860489268 196585908169) |}]
  ;;

  let%expect_test "little-endian IDs span document boundaries and the final target is \
                   checked"
    =
    let directory = Filename_unix.temp_dir "climbmix" ".tokens" in
    Exn.protect
      ~finally:(fun () ->
        List.iter (Sys_unix.ls_dir directory) ~f:(fun file ->
          Core_unix.unlink (Filename.concat directory file));
        Core_unix.rmdir directory)
      ~f:(fun () ->
        let write name data =
          Out_channel.write_all (Filename.concat directory name) ~data
        in
        write "train.bin" "\001\000\119\055\255\124";
        write "val.bin" "\001\000\000\000\000\125";
        let data = load ~directory in
        let sample split =
          sampler data ~context:2 ~replica:0 ~seed:654356 ~skip:0 ~batch_size:1 ~split
        in
        print_s [%sexp (sample `Train : Value.t)];
        [%expect {| (Tensor ((1 14199 31999)) (dims (1 3)) (type_ Int64)) |}];
        require_does_raise (fun () -> sample `Validation);
        [%expect
          {|
          ("Invalid TokenMonster ID"
            (split    Validation)
            (position 2)
            (id       32000))
          |}])
  ;;
end
