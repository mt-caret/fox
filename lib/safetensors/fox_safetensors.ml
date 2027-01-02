open! Core
open! Fox_core

type 'a contents =
  { metadata : string String.Map.t
  ; tensors : 'a
  }

type t = Tensor.t String.Map.t contents

module Header = struct
  type entry =
    { name : string
    ; shape : Shape.t
    ; start : int
    ; stop : int
    }

  let max_header_bytes = 100_000_000

  (* A JSON escape such as a lone low surrogate can produce invalid UTF-8 even when the
     header itself is valid UTF-8. Check keys and strings after decoding. *)
  let check_utf8 s =
    if not (Stdlib.String.is_valid_utf_8 s)
    then invalid_arg "SafeTensors names and metadata must be UTF-8"
  ;;

  let object_fields (json : Yojson.Basic.t) =
    match json with
    | `Assoc pairs ->
      List.iter pairs ~f:(fun (key, _) -> check_utf8 key);
      (match String.Map.of_alist pairs with
       | `Ok fields -> fields
       | `Duplicate_key key ->
         raise_s [%message "Duplicate SafeTensors field" (key : string)])
    | _ -> invalid_arg "Expected a JSON object"
  ;;

  let string = function
    | `String x ->
      check_utf8 x;
      x
    | _ -> invalid_arg "Expected a JSON string"
  ;;

  let size = function
    | `Int n when n >= 0 -> n
    | _ -> invalid_arg "Expected a nonnegative integer"
  ;;

  let encoding (type_ : Type.Packed.t) =
    match type_ with
    | T Float -> "F64", 8
    | T Float32 -> "F32", 4
    | T Bfloat16 -> "BF16", 2
    | T Int64 -> "I64", 8
    | T Bool -> "BOOL", 1
  ;;

  let element_type dtype =
    match
      List.find Type.Packed.all ~f:(fun type_ ->
        String.equal dtype (fst (encoding type_)))
    with
    | Some type_ -> type_
    | None -> raise_s [%message "Unsupported SafeTensors dtype" (dtype : string)]
  ;;

  let byte_size ~width dims =
    (* Check products even if another axis is empty. A zero dimension must not hide a
       stride that cannot be represented in the host indexing type. *)
    let size_without_empty_axes =
      Iarray.fold dims ~init:width ~f:(fun acc dim ->
        let dim = Int.max dim 1 in
        if acc > Int.max_value / dim
        then invalid_arg "Tensor byte size overflows"
        else acc * dim)
    in
    if Iarray.exists dims ~f:(( = ) 0) then 0 else size_without_empty_axes
  ;;

  let entry ~name json =
    let fields = object_fields json in
    let field key =
      match Map.find fields key with
      | Some x -> x
      | None -> raise_s [%message "Missing tensor field" (key : string)]
    in
    let type_ = element_type (field "dtype" |> string) in
    let dims =
      match field "shape" with
      | `List dims when List.length dims <= 16 -> List.map dims ~f:size |> Iarray.of_list
      | _ -> invalid_arg "Expected an array of up to 16 dimensions"
    in
    let start, stop =
      match field "data_offsets" with
      | `List [ a; b ] -> size a, size b
      | _ -> invalid_arg "Expected two data offsets"
    in
    if Map.length fields <> 3 then invalid_arg "Unexpected tensor field";
    let _, width = encoding type_ in
    let bytes = byte_size ~width dims in
    if stop - start <> bytes
    then
      raise_s [%message "Tensor size mismatch" (bytes : int) (start : int) (stop : int)];
    { name; shape = { dims; type_ }; start; stop }
  ;;

  (* This format has at most three levels of nesting. Bound depth before building the JSON
     tree. Yojson also understands extensions such as comments and unquoted identifiers,
     which have no place in a header. *)
  let parse json =
    if not (Char.equal json.[0] '{' && Stdlib.String.is_valid_utf_8 json)
    then invalid_arg "Expected a UTF-8 JSON object";
    let rec scan i ~depth =
      if i < String.length json
      then (
        match json.[i] with
        | '"' -> quoted (i + 1) ~depth
        | '{' | '[' ->
          if depth = 3 then invalid_arg "SafeTensors header nested too deeply";
          scan (i + 1) ~depth:(depth + 1)
        | '}' | ']' -> scan (i + 1) ~depth:(depth - 1)
        | ' ' | '\t' | '\r' | '\n' | ',' | ':' -> scan (i + 1) ~depth
        | '0' .. '9' -> integer i ~depth ~acc:0
        | _ -> invalid_arg "Unexpected character in SafeTensors header")
    (* Some versions of Yojson can wrap a large literal back into range. Check before each
       multiply and add. Digits inside quoted strings are just text. *)
    and integer i ~depth ~acc =
      if i < String.length json
      then (
        match json.[i] with
        | '0' .. '9' as c ->
          let digit = Char.to_int c - Char.to_int '0' in
          if acc > (Int.max_value - digit) / 10
          then invalid_arg "SafeTensors integer exceeds the host range";
          integer (i + 1) ~depth ~acc:((10 * acc) + digit)
        | _ -> scan i ~depth)
    and quoted i ~depth =
      if i < String.length json
      then (
        match json.[i] with
        | '"' -> scan (i + 1) ~depth
        | '\\' -> quoted (i + 2) ~depth
        | c when Char.to_int c < 32 -> invalid_arg "Unescaped control character"
        | _ -> quoted (i + 1) ~depth)
    in
    scan 0 ~depth:0;
    object_fields (Yojson.Basic.from_string json)
  ;;

  let write out ({ metadata; tensors } : t) =
    if Map.mem tensors "__metadata__"
    then invalid_arg "SafeTensors reserves the tensor name __metadata__";
    (* Align every payload without gaps. [Map.to_alist] supplies the name tie-break. *)
    let width tensor = snd (encoding (Tensor.type_ tensor)) in
    let ordered =
      Map.to_alist tensors
      |> List.stable_sort ~compare:(fun (_, a) (_, b) -> Int.compare (width b) (width a))
    in
    let total, fields =
      List.fold_map ordered ~init:0 ~f:(fun start (name, tensor) ->
        check_utf8 name;
        let { Shape.dims; type_ } = Tensor.shape tensor in
        let dtype, width = encoding type_ in
        let bytes = byte_size ~width dims in
        if bytes > Int.max_value - start then invalid_arg "SafeTensors payload too large";
        let stop = start + bytes in
        let field =
          `Assoc
            [ "dtype", `String dtype
            ; "shape", `List (List.map (Iarray.to_list dims) ~f:(fun d -> `Int d))
            ; "data_offsets", `List [ `Int start; `Int stop ]
            ]
        in
        stop, (name, field))
    in
    let fields =
      if Map.is_empty metadata
      then fields
      else (
        let items =
          Map.to_alist metadata
          |> List.map ~f:(fun (key, value) ->
            check_utf8 key;
            check_utf8 value;
            key, `String value)
        in
        ("__metadata__", `Assoc items) :: fields)
    in
    let json = Yojson.Basic.to_string (`Assoc fields) in
    let len = String.length json in
    let padded = Int.round_up len ~to_multiple_of:8 in
    if padded > max_header_bytes then invalid_arg "SafeTensors header too large";
    if total > Int.max_value - 8 - padded then invalid_arg "SafeTensors file too large";
    let prefix = Bytes.create 8 in
    Stdlib.Bytes.set_int64_le prefix 0 (Int64.of_int padded);
    Out_channel.output out ~buf:prefix ~pos:0 ~len:8;
    Out_channel.output_string out json;
    Out_channel.output_string out (String.make (padded - len) ' ');
    ordered
  ;;

  let read input ~length =
    let n = Stdlib.String.get_int64_le (Stdlib.really_input_string input 8) 0 in
    let available = Int64.of_int (length - 8) in
    if Int64.(n <= 0L || n > of_int max_header_bytes || n > available)
    then raise_s [%message "Invalid SafeTensors header length" (n : int64)];
    let len = Int64.to_int_exn n in
    let json = Stdlib.really_input_string input len in
    let fields = parse json in
    let metadata =
      match Map.find fields "__metadata__" with
      | None -> String.Map.empty
      | Some value -> Map.map (object_fields value) ~f:string
    in
    let tensors =
      Map.remove fields "__metadata__"
      |> Map.to_alist
      |> List.map ~f:(fun (name, json) ->
        Or_error.try_with (fun () -> entry ~name json)
        |> Or_error.tag_s ~tag:[%message "SafeTensors tensor" (name : string)]
        |> Or_error.ok_exn)
      (* Empty tensors at a boundary precede the nonempty tensor starting there. *)
      |> List.sort ~compare:(fun a b ->
        match Int.compare a.start b.start with
        | 0 -> Int.compare a.stop b.stop
        | c -> c)
    in
    let consumed =
      List.fold tensors ~init:0 ~f:(fun cursor { name; start; stop; shape = _ } ->
        if cursor <> start
        then
          raise_s
            [%message
              "Gap or overlap in SafeTensors data"
                (name : string)
                (cursor : int)
                (start : int)];
        stop)
    in
    let available = length - 8 - len in
    if available <> consumed
    then raise_s [%message "Payload length mismatch" (consumed : int) (available : int)];
    { metadata; tensors }
  ;;
end

let fold ?(max_bytes = Int.max_value) path ~init ~f =
  Or_error.try_with (fun () ->
    if max_bytes < 0 then invalid_arg "SafeTensors byte limit must be nonnegative";
    In_channel.with_file path ~f:(fun input ->
      let length = In_channel.length input |> Int64.to_int_exn in
      if length > max_bytes
      then
        raise_s
          [%message "SafeTensors file exceeds limit" (length : int) (max_bytes : int)];
      if length < 8 then invalid_arg "Missing SafeTensors header length";
      let { metadata; tensors } = Header.read input ~length in
      let buf = Bytes.create 65536 in
      let tensors =
        List.fold tensors ~init ~f:(fun acc { name; shape; start = _; stop = _ } ->
          let tensor = Tensor.zeros_of_shape shape in
          Fox_tensor_io.transfer (Read input) buf tensor;
          f acc ~name tensor)
      in
      { metadata; tensors }))
  |> Or_error.tag_s ~tag:[%message "Fox_safetensors" (path : string)]
;;

let load ?max_bytes path =
  fold ?max_bytes path ~init:String.Map.empty ~f:(fun tensors ~name tensor ->
    Map.set tensors ~key:name ~data:tensor)
;;

let load_exn ?max_bytes path = load ?max_bytes path |> Or_error.ok_exn

let save ~path t =
  Or_error.try_with (fun () ->
    Fox_tensor_io.with_atomic_output ~path ~f:(fun out ->
      let ordered = Header.write out t in
      let buf = Bytes.create 65536 in
      List.iter ordered ~f:(fun (_, tensor) ->
        Fox_tensor_io.transfer (Write out) buf tensor)))
  |> Or_error.tag_s ~tag:[%message "Fox_safetensors.save" (path : string)]
;;

let save_exn ~path t = save ~path t |> Or_error.ok_exn
