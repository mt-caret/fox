open! Core
open! Ox_kernel
open! Fox_core
module Binary = Stdlib.Bytes
module Array1 = Unboxed_indexing.Bigarray.Array1

type channel =
  | Read of In_channel.t
  | Write of Out_channel.t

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
           In_channel.really_input_exn input ~buf ~pos:0 ~len;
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
        | _ -> invalid_arg "Fox_checkpoint: invalid Boolean payload")
;;

let magic = "FOXCKPT1"
let schema def = Sexp.to_string_mach [%sexp (def : Value_tree.Def.t)] ^ "\n"
let check_step step = if step < 0 then invalid_arg "Fox_checkpoint: negative step"

let save (type a) (module T : Treeable.S with type t = a) ~path ~step ~seed (state : a) =
  check_step step;
  let tree = T.tree_of_t state in
  let tmp, out =
    Filename_unix.open_temp_file ~in_dir:(Filename.dirname path) "fox" ".tmp"
  in
  try
    let buf = Bytes.create 65536 in
    Binary.set_int64_le buf 0 (Int64.of_int step);
    Binary.set_int64_le buf 8 (Int64.of_int seed);
    Out_channel.output_string out magic;
    Out_channel.output out ~buf ~pos:0 ~len:16;
    Out_channel.output_string out (schema (Value_tree.to_def tree));
    List.iter (Value_tree.flatten tree) ~f:(fun leaf ->
      transfer (Write out) buf (Value.to_tensor_exn leaf));
    Out_channel.close out;
    Core_unix.rename ~src:tmp ~dst:path
  with
  | exn ->
    Out_channel.close_no_err out;
    Core_unix.unlink tmp;
    raise exn
;;

let load (type a) (module T : Treeable.S with type t = a) ~path ~(like : a) =
  let def = Value_tree.to_def (T.tree_of_t like) in
  In_channel.with_file path ~f:(fun input ->
    let expect expected =
      let len = String.length expected in
      let buf = Bytes.create len in
      In_channel.really_input_exn input ~buf ~pos:0 ~len;
      if not (String.equal expected (Bytes.to_string buf))
      then invalid_arg "Fox_checkpoint: incompatible version or parameter tree"
    in
    expect magic;
    let buf = Bytes.create 65536 in
    In_channel.really_input_exn input ~buf ~pos:0 ~len:16;
    let step = Int64.to_int_exn (Binary.get_int64_le buf 0) in
    check_step step;
    let seed = Int64.to_int_exn (Binary.get_int64_le buf 8) in
    expect (schema def);
    let values =
      List.map (Value_tree.Def.flatten def) ~f:(fun shape ->
        let tensor = Tensor.zeros_of_shape shape in
        transfer (Read input) buf tensor;
        Value.of_tensor tensor)
    in
    if Option.is_some (In_channel.input_char input)
    then invalid_arg "Fox_checkpoint: trailing data";
    step, seed, T.t_of_tree (Value_tree.unflatten values ~def))
;;
