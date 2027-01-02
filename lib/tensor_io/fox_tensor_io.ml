open! Core
open! Ox_kernel
open! Fox_core
module Binary = Stdlib.Bytes
module Array1 = Unboxed_indexing.Bigarray.Array1

type channel =
  | Read of In_channel.t
  | Write of Out_channel.t

let replace ~in_dir ~path ~f =
  let existing_perm =
    match Core_unix.stat path with
    | { st_kind = S_DIR; _ } ->
      raise_s [%message "Output path is a directory" (path : string)]
    | { st_kind = S_REG | S_CHR | S_BLK | S_LNK | S_FIFO | S_SOCK; st_perm; _ } ->
      Some (st_perm land 0o777)
    | exception Core_unix.Unix_error (ENOENT, _, _) -> None
  in
  let tmp, out =
    Filename_unix.open_temp_file
      ~in_dir
      ~perm:(if Option.is_some existing_perm then 0o600 else 0o666)
      "fox"
      ".tmp"
  in
  try
    f out;
    Out_channel.flush out;
    let fd = Core_unix.descr_of_out_channel out in
    (* Respect the umask for new files, but retain existing access on replacement. *)
    Option.iter existing_perm ~f:(fun perm -> Core_unix.fchmod fd ~perm);
    Core_unix.fsync fd;
    Out_channel.close out;
    Core_unix.rename ~src:tmp ~dst:path
  with
  | exn ->
    let backtrace = Backtrace.Exn.most_recent () in
    Out_channel.close_no_err out;
    (try Core_unix.unlink tmp with
     | _ -> ());
    Exn.raise_with_original_backtrace exn backtrace
;;

let with_atomic_output ~path ~f =
  let in_dir = Filename.dirname path in
  let directory = Core_unix.openfile in_dir ~mode:[ O_RDONLY; O_CLOEXEC ] in
  Exn.protect
    ~finally:(fun () -> Core_unix.close directory)
    ~f:(fun () ->
      replace ~in_dir ~path ~f;
      (* Rename only makes the new name visible. Sync the containing directory to persist
         the replacement. There is no temporary file to clean up here. *)
      Core_unix.fsync directory)
;;

let read_exact input buf ~len =
  match In_channel.really_input input ~buf ~pos:0 ~len with
  | Some () -> ()
  | None -> raise_s [%message "Truncated tensor payload"]
;;

(* Transfer large tensors in bounded chunks, with little-endian elements. *)
let transfer channel buf (Tensor.T tensor) =
  if Bytes.length buf < 8 then invalid_arg "Fox_tensor_io.transfer: short scratch buffer";
  let length = Tensor.Typed.length tensor in
  let flat a = Bigarray.reshape_1 a length in
  let chunks width ~encode ~decode =
    let capacity = Bytes.length buf / width in
    let rec loop start =
      if start < length
      then (
        let count = Int.min (length - start) capacity in
        let len = count * width in
        (match channel with
         | Write out ->
           for i = 0 to count - 1 do
             encode (start + i) (i * width)
           done;
           Out_channel.output out ~buf ~pos:0 ~len
         | Read input ->
           read_exact input buf ~len;
           for i = 0 to count - 1 do
             decode (start + i) (i * width)
           done);
        loop (start + count))
    in
    loop 0
  in
  match Tensor.Typed.type_ tensor with
  | Float ->
    let a = flat (Tensor.Private.to_bigarray tensor) in
    chunks
      8
      ~encode:(fun i p -> Binary.set_int64_le buf p (Int64.bits_of_float a.{i}))
      ~decode:(fun i p -> a.{i} <- Int64.float_of_bits (Binary.get_int64_le buf p))
  | Float32 ->
    let a = flat (Tensor.Private.to_float32_bigarray tensor) in
    chunks
      4
      ~encode:(fun i p ->
        Binary.set_int32_le buf p (Float32.to_bits (F32.box (Array1.get_float32 a i))))
      ~decode:(fun i p ->
        Array1.set_float32 a i (F32.unbox (Float32.of_bits (Binary.get_int32_le buf p))))
  | Bfloat16 ->
    let a = flat (Tensor.Private.to_bfloat16_bigarray tensor) in
    chunks
      2
      ~encode:(fun i p -> Binary.set_uint16_le buf p a.{i})
      ~decode:(fun i p -> a.{i} <- Binary.get_uint16_le buf p)
  | Int64 ->
    let a = flat (Tensor.Private.to_int64_bigarray tensor) in
    chunks
      8
      ~encode:(fun i p -> Binary.set_int64_le buf p a.{i})
      ~decode:(fun i p -> a.{i} <- Binary.get_int64_le buf p)
  | Bool ->
    let a = flat (Tensor.Private.to_char_bigarray tensor) in
    let checked i = function
      | ('\000' | '\001') as x -> x
      | byte ->
        raise_s
          [%message
            "Invalid Boolean payload" ~index:(i : int) ~byte:(Char.to_int byte : int)]
    in
    chunks
      1
      ~encode:(fun i p -> Bytes.set buf p (checked i a.{i}))
      ~decode:(fun i p -> a.{i} <- checked i (Bytes.get buf p))
;;
