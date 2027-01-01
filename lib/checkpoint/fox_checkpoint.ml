open! Core
open! Fox_core
module Binary = Stdlib.Bytes

let magic = "FOXCKPT"
let version = '1'

(* The precise spelling of this S-expression is part of version 1. Keep the byte fixture
   in test_checkpoint.ml stable when changing internal tree or shape types. *)
let schema def = Sexp.to_string_mach [%sexp (def : Value_tree.Def.t)] ^ "\n"
let check_step step = if step < 0 then invalid_arg "Fox_checkpoint: negative step"

let save (type a) (module T : Treeable.S with type t = a) ~path ~step ~seed (state : a) =
  check_step step;
  let tree = T.tree_of_t state in
  let existing_perm =
    match Core_unix.stat path with
    | { st_perm; _ } -> Some (st_perm land 0o777)
    | exception Core_unix.Unix_error (ENOENT, _, _) -> None
  in
  let tmp, out =
    Filename_unix.open_temp_file
      ~in_dir:(Filename.dirname path)
      ~perm:(Option.value existing_perm ~default:0o666)
      "fox"
      ".tmp"
  in
  try
    let buf = Bytes.create 65536 in
    Binary.set_int64_le buf 0 (Int64.of_int step);
    Binary.set_int64_le buf 8 (Int64.of_int seed);
    Out_channel.output_string out magic;
    Out_channel.output_char out version;
    Out_channel.output out ~buf ~pos:0 ~len:16;
    Out_channel.output_string out (schema (Value_tree.to_def tree));
    List.iter (Value_tree.flatten tree) ~f:(fun leaf ->
      Fox_tensor_io.transfer (Write out) buf (Value.to_tensor_exn leaf));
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

let read (type a) (module T : Treeable.S with type t = a) ~path ~(like : a) =
  let def = Value_tree.to_def (T.tree_of_t like) in
  In_channel.with_file path ~f:(fun input ->
    let next_char () =
      match In_channel.input_char input with
      | Some c -> c
      | None -> raise_s [%message "Truncated checkpoint"]
    in
    (* Compare incrementally so a shorter but complete schema reports a mismatch. Never
       read an unbounded header line from the file. *)
    let expect expected ~error =
      String.iter expected ~f:(fun c ->
        if not (Char.equal (next_char ()) c) then raise_s (Sexp.Atom error))
    in
    expect magic ~error:"Not a Fox checkpoint";
    let actual = next_char () in
    if not (Char.equal actual version)
    then
      raise_s
        [%message
          "Unsupported checkpoint version" (actual : char) ~expected:(version : char)];
    let buf = Bytes.create 65536 in
    Fox_tensor_io.read_exact input buf ~len:16;
    let read_int field offset =
      let value = Binary.get_int64_le buf offset in
      match Int64.to_int value with
      | Some n -> n
      | None ->
        raise_s
          [%message "Checkpoint integer out of range" (field : string) (value : int64)]
    in
    let step = read_int "step" 0 in
    if step < 0 then raise_s [%message "Negative checkpoint step" (step : int)];
    let seed = read_int "seed" 8 in
    expect
      (schema def)
      ~error:"Checkpoint field names, shapes or element types do not match the template";
    let values =
      List.map (Value_tree.Def.flatten def) ~f:(fun shape ->
        let tensor = Tensor.zeros_of_shape shape in
        Fox_tensor_io.transfer (Read input) buf tensor;
        Value.of_tensor tensor)
    in
    if Option.is_some (In_channel.input_char input)
    then raise_s [%message "Trailing data after checkpoint"];
    ~step, ~seed, ~state:(T.t_of_tree (Value_tree.unflatten values ~def)))
;;

let load state ~path ~like =
  Or_error.try_with (fun () -> read state ~path ~like)
  |> Or_error.tag_s ~tag:[%message "Fox_checkpoint.load" (path : string)]
;;

let load_exn state ~path ~like = load state ~path ~like |> Or_error.ok_exn
