open! Core
open! Ox_kernel
open! Fox_core
module Binary = Stdlib.Bytes
module Array1 = Unboxed_indexing.Bigarray.Array1

type channel =
  | Read of In_channel.t
  | Write of Out_channel.t

let read_exact input buf ~len =
  match In_channel.really_input input ~buf ~pos:0 ~len with
  | Some () -> ()
  | None -> raise_s [%message "Truncated checkpoint"]
;;

(* Size and allocate only according to the caller's trusted tree. Stream large tensors in
   bounded chunks and encode numeric elements in little-endian order. *)
let transfer channel buf (Tensor.T tensor) =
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
    chunks
      1
      ~encode:(fun i p -> Bytes.set buf p a.{i})
      ~decode:(fun i p ->
        match Bytes.get buf p with
        | ('\000' | '\001') as x -> a.{i} <- x
        | byte ->
          raise_s
            [%message
              "Invalid Boolean payload" ~index:(i : int) ~byte:(Char.to_int byte : int)])
;;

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
      transfer (Write out) buf (Value.to_tensor_exn leaf));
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

let with_header ~path ~def ~f =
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
    read_exact input buf ~len:16;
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
    f input buf ~step ~seed)
;;

let read (type a) (module T : Treeable.S with type t = a) ~path ~(like : a) =
  let def = Value_tree.to_def (T.tree_of_t like) in
  with_header ~path ~def ~f:(fun input buf ~step ~seed ->
    let values =
      List.map (Value_tree.Def.flatten def) ~f:(fun shape ->
        let tensor = Tensor.zeros_of_shape shape in
        transfer (Read input) buf tensor;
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

module Sharded = struct
  module Manifest = Shard_manifest
  module Layout = Sharding.Tree

  type t =
    { path : string
    ; layout : Layout.t
    ; manifest : Manifest.t
    }

  let plan ~path ~layout ~step ~seed =
    check_step step;
    { path; layout; manifest = Manifest.create layout ~step ~seed }
  ;;

  let pending t = Filename.concat t.path "pending.sexp"
  let published path = Filename.concat path "manifest.sexp"
  let directory path ~replica = Filename.concat path [%string "replica-%{replica#Int}"]
  let data dir ~index = Filename.concat dir [%string "%{index#Int}.fox"]
  let marker dir = Filename.concat dir "done"
  let metadata t = Sexp.to_string_mach (Manifest.sexp_of_t t.manifest) ^ "\n"

  let sync_directory path =
    let fd = Core_unix.openfile path ~mode:[ O_RDONLY; O_CLOEXEC ] in
    Exn.protect ~f:(fun () -> Core_unix.fsync fd) ~finally:(fun () -> Core_unix.close fd)
  ;;

  let prepare t =
    Core_unix.mkdir t.path;
    Out_channel.with_file (pending t) ~f:(fun out ->
      Out_channel.output_string out (metadata t);
      Out_channel.flush out;
      Core_unix.fsync (Core_unix.descr_of_out_channel out));
    sync_directory t.path;
    sync_directory (Filename.dirname t.path)
  ;;

  let check_pending t =
    if not (String.equal (In_channel.read_all (pending t)) (metadata t))
    then raise_s [%message "Workers disagree on the sharded checkpoint plan"]
  ;;

  let write (type a) t (module T : Treeable.S with type t = a) ~replica (state : a) =
    let tree = T.tree_of_t state in
    Layout.check_local t.layout (Value_tree.to_def tree);
    let manifest = t.manifest in
    if replica < 0 || replica >= Iarray.length manifest.devices
    then raise_s [%message "Invalid checkpoint replica" (replica : int)];
    check_pending t;
    let dir = directory t.path ~replica in
    (match Core_unix.mkdir dir with
     | () -> ()
     | exception Core_unix.Unix_error (EEXIST, _, _) ->
       raise_s [%message "Checkpoint replica has already started writing" (replica : int)]);
    List.iteri
      (List.zip_exn manifest.leaves (Value_tree.flatten tree))
      ~f:(fun index (leaf, value) ->
        match List.find leaf.pieces ~f:(fun piece -> piece.replica = replica) with
        | None -> ()
        | Some piece ->
          let tensor = Value.to_tensor_exn value in
          let valid =
            Iarray.foldi piece.lengths ~init:tensor ~f:(fun dim tensor stop ->
              if stop = (Tensor.dims tensor).:(dim)
              then tensor
              else Tensor.slice tensor ~dim ~start:0 ~stop)
          in
          save
            (module Value)
            ~path:(data dir ~index)
            ~step:manifest.step
            ~seed:manifest.seed
            (Value.of_tensor valid));
    sync_directory dir;
    Core_unix.mkdir (marker dir);
    sync_directory dir
  ;;

  let publish t =
    check_pending t;
    Iarray.iter t.manifest.devices ~f:(fun replica ->
      match Core_unix.stat (marker (directory t.path ~replica)) with
      | _ -> ()
      | exception Core_unix.Unix_error (ENOENT, _, _) ->
        raise_s [%message "Incomplete checkpoint replica" (replica : int)]);
    (* Each writer synced its own directory. Persist the entries for those directories in
       the parent before making the manifest visible. *)
    sync_directory t.path;
    Core_unix.rename ~src:(pending t) ~dst:(published t.path);
    sync_directory t.path
  ;;

  let element_bytes (Type.Packed.T type_) =
    match type_ with
    | Float -> 8
    | Float32 -> 4
    | Bfloat16 -> 2
    | Int64 -> 8
    | Bool -> 1
  ;;

  let bytes ~width dims =
    if Iarray.mem dims 0 ~equal:Int.equal
    then 0
    else
      Iarray.fold dims ~init:width ~f:(fun bytes dim ->
        if bytes > Int.max_value / dim
        then raise_s [%message "Checkpoint shard size overflows"];
        bytes * dim)
  ;;

  let read_leaf
    ~path
    ~(manifest : Manifest.t)
    ~index
    ~replica
    ~layout
    (leaf : Manifest.leaf)
    =
    let ({ Shape.dims; type_ } as shape) = Sharding.local_shape layout in
    let slice = Sharding.slice layout ~replica in
    let width = element_bytes type_ in
    ignore (bytes ~width dims : int);
    let tensor = Tensor.zeros_of_shape shape in
    let flat = Tensor.reshape tensor ~dims:[: Tensor.length tensor :] in
    List.iter leaf.pieces ~f:(fun piece ->
      match Manifest.runs piece ~slice ~dims with
      | None -> ()
      | Some runs ->
        let path = data (directory path ~replica:piece.replica) ~index in
        let def = Value_tree.Def.leaf_of_shape { shape with dims = piece.lengths } in
        with_header ~path ~def ~f:(fun input buf ~step ~seed ->
          if step <> manifest.step || seed <> manifest.seed
          then
            raise_s
              [%message
                "Checkpoint shard belongs to a different step or seed" (path : string)];
          let start = In_channel.pos input in
          let expected = bytes ~width piece.lengths in
          if Int64.(In_channel.length input - start <> of_int expected)
          then
            raise_s
              [%message
                "Unexpected checkpoint shard size" (path : string) (expected : int)];
          runs ~f:(fun ~source ~destination ~length ->
            let offset = Int64.(start + of_int Int.(source * width)) in
            if Int64.(In_channel.pos input <> offset) then In_channel.seek input offset;
            transfer (Read input) buf (Tensor.sub_left flat ~pos:destination ~len:length))));
    Value.of_tensor tensor
  ;;

  let read (type a) (module T : Treeable.S with type t = a) ~path ~layout ~replica =
    let mesh = Manifest.mesh layout in
    if replica < 0 || replica >= Mesh.replicas mesh
    then raise_s [%message "Invalid checkpoint replica" (replica : int)];
    let manifest =
      In_channel.read_all (published path) |> Sexp.of_string |> Manifest.t_of_sexp
    in
    check_step manifest.step;
    Manifest.validate manifest ~layout;
    let values =
      List.zip_exn (Layout.leaves layout) manifest.leaves
      |> List.mapi ~f:(fun index ((~path:_, ~layout), leaf) ->
        read_leaf ~path ~manifest ~index ~replica ~layout leaf)
    in
    let state =
      T.t_of_tree (Value_tree.unflatten values ~def:(Layout.local_def layout))
    in
    (* A decoder may read just its own fields and silently drop extra leaves. *)
    Layout.check_local layout (Value_tree.to_def (T.tree_of_t state));
    ~step:manifest.step, ~seed:manifest.seed, ~state
  ;;

  let load state ~path ~layout ~replica =
    Or_error.try_with (fun () -> read state ~path ~layout ~replica)
    |> Or_error.tag_s
         ~tag:[%message "Fox_checkpoint.Sharded.load" (path : string) (replica : int)]
  ;;

  let load_exn state ~path ~layout ~replica =
    load state ~path ~layout ~replica |> Or_error.ok_exn
  ;;
end
