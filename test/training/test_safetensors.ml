open! Core
open! Fox_core
open! Expect_test_helpers_core

let file ?(payload = "") header =
  let length = Bytes.create 8 in
  Stdlib.Bytes.set_int64_le length 0 (Int64.of_int (String.length header));
  Bytes.to_string length ^ header ^ payload
;;

let with_file data ~f =
  let path = Filename_unix.temp_file "fox" ".safetensors" in
  Exn.protect
    ~f:(fun () ->
      Out_channel.write_all path ~data;
      f path)
    ~finally:(fun () -> Core_unix.unlink path)
;;

let rec sanitize ~path (sexp : Sexp.t) =
  match sexp with
  | Atom s when String.equal s path -> Sexp.Atom "fixture.safetensors"
  | Atom _ -> sexp
  | List xs -> List (List.map xs ~f:(sanitize ~path))
;;

let fixture =
  file
    {|{"__metadata__":{"format":"pt","text":"escaped \" }"},
       "weight":{"dtype":"F32","shape":[1,2],"data_offsets":[8,16]},
       "empty":{"shape":[3,0],"dtype":"F32","data_offsets":[8,8]},
       "step":{"dtype":"I64","data_offsets":[0,8],"shape":[]},
       "valid":{"dtype":"BOOL","shape":[2],"data_offsets":[16,18]},
       "scale":{"dtype":"BF16","shape":[1],"data_offsets":[18,20]},
       "bias":{"dtype":"F64","shape":[],"data_offsets":[20,28]}}  |}
    ~payload:
      ("\001\000\000\000\000\000\000\000"
       ^ "\000\000\192\063\000\000\032\192\001\000\128\063"
       ^ "\000\000\000\000\000\000\004\064")
;;

let%expect_test "tensors have independent storage and use little-endian file order" =
  with_file fixture ~f:(fun path ->
    let { Fox_safetensors.metadata; tensors } = Fox_safetensors.load_exn path in
    print_s [%sexp (metadata : string String.Map.t)];
    [%expect {|
      ((format pt)
       (text   "escaped \" }"))
      |}];
    print_s [%sexp (tensors : Tensor.t String.Map.t)];
    [%expect
      {|
      ((bias 2.5)
       (empty ((dims (3 0))))
       (scale (1))
       (step 1)
       (valid (true false))
       (weight ((1.5 -2.5))))
      |}];
    Fox_safetensors.fold path ~init:() ~f:(fun () ~name tensor ->
      print_s [%message (name : string) ~shape:(Tensor.dims tensor : int iarray)])
    |> Or_error.ok_exn
    |> ignore;
    [%expect
      {|
      ((name step) (shape ()))
      ((name empty) (shape (3 0)))
      ((name weight) (shape (1 2)))
      ((name valid) (shape (2)))
      ((name scale) (shape (1)))
      ((name bias) (shape ()))
      |}])
;;

let reject ?max_bytes data =
  with_file data ~f:(fun path ->
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      Fox_safetensors.load_exn ?max_bytes path))
;;

let%expect_test "escaped names and metadata must decode to Unicode scalar values" =
  reject (file {|{"\uDC00":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors names and metadata must be UTF-8"))
    |}];
  reject (file {|{"__metadata__":{"\uDC00":"ok"}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors names and metadata must be UTF-8"))
    |}];
  reject (file {|{"__metadata__":{"key":"\uDC00"}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors names and metadata must be UTF-8"))
    |}];
  with_file
    (file
       {|{"__metadata__":{"\uD83D\uDE03":"\uD834\uDD1E"},
          "\uD83D\uDE03":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}|})
    ~f:(fun path ->
      let { Fox_safetensors.metadata; tensors } = Fox_safetensors.load_exn path in
      print_endline (List.hd_exn (Map.keys tensors));
      print_endline (Map.find_exn metadata "😃"));
  [%expect {|
    😃
    𝄞
    |}]
;;

let%expect_test "reject malformed or excessive headers before allocating tensor data" =
  reject "short";
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "Missing SafeTensors header length"))
    |}];
  reject "\001\225\245\005\000\000\000\000";
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Invalid SafeTensors header length" (n 100000001)))
    |}];
  reject ~max_bytes:(-1) (file "{}");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors byte limit must be nonnegative"))
    |}];
  reject ~max_bytes:4 "12345";
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("SafeTensors file exceeds limit"
       (length    5)
       (max_bytes 4)))
    |}];
  reject ~max_bytes:9 (file "{}");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("SafeTensors file exceeds limit"
       (length    10)
       (max_bytes 9)))
    |}];
  reject (file "{\"bad\255utf8\":{}}");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "Expected a UTF-8 JSON object"))
    |}];
  reject (file {|{"x":{},"\u0078":{}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Duplicate SafeTensors field" (key x)))
    |}];
  reject (file {|{"x":{"dtype":"BOOL","dtype":"F32"}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (("SafeTensors tensor"          (name x))
      ("Duplicate SafeTensors field" (key  dtype))))
    |}];
  reject (file {|{"__metadata__":{"step":1}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "Expected a JSON string"))
    |}];
  reject (file {|{"x":{"dtype":"F16","shape":[0],"data_offsets":[0,0]}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (("SafeTensors tensor"            (name  x))
      ("Unsupported SafeTensors dtype" (dtype F16))))
    |}]
;;

let%expect_test "validate all ranges and shapes before publishing the first tensor" =
  let scalar = {|{"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}|} in
  reject (file scalar ~payload:"123");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Payload length mismatch"
       (consumed  4)
       (available 3)))
    |}];
  reject (file scalar ~payload:"12345");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Payload length mismatch"
       (consumed  4)
       (available 5)))
    |}];
  reject (file {|{"x":{"dtype":"I64","shape":[2],"data_offsets":[0,8]}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (("SafeTensors tensor" (name x))
      ("Tensor size mismatch"
        (bytes 16)
        (start 0)
        (stop  8))))
    |}];
  reject
    (file {|{"x":{"dtype":"I64","shape":[4000000000,4000000000],"data_offsets":[0,0]}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (("SafeTensors tensor" (name x))
      (Invalid_argument "Tensor byte size overflows")))
    |}];
  reject (file {|{"x":{"dtype":"BOOL","shape":[1],"data_offsets":[1,2]}}|} ~payload:"00");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Gap or overlap in SafeTensors data"
       (name   x)
       (cursor 0)
       (start  1)))
    |}];
  let overlap =
    file
      {|{"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
            "y":{"dtype":"F32","shape":[],"data_offsets":[2,6]}}|}
      ~payload:"123456"
  in
  with_file overlap ~f:(fun path ->
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      Fox_safetensors.fold path ~init:() ~f:(fun () ~name _ -> print_endline name)
      |> Or_error.ok_exn));
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Gap or overlap in SafeTensors data"
       (name   y)
       (cursor 4)
       (start  2)))
    |}];
  reject (file {|{"x":{"dtype":"BOOL","shape":[],"data_offsets":[0,1]}}|} ~payload:"\002");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     ("Invalid Boolean payload"
       (index 0)
       (byte  2)))
    |}]
;;

let%expect_test "reject deeply nested metadata and nonstandard header syntax" =
  reject (file {|{"__metadata__":{"unexpected":[[]]}}|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors header nested too deeply"))
    |}];
  reject (file {|{ /* comment */ }|});
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "Unexpected character in SafeTensors header"))
    |}]
;;

let%expect_test "a callback error stops the stream and is returned to the caller" =
  with_file fixture ~f:(fun path ->
    require_does_raise ~sanitize:(sanitize ~path) (fun () ->
      Fox_safetensors.fold path ~init:() ~f:(fun () ~name _ ->
        print_endline name;
        failwith "caller stopped")
      |> Or_error.ok_exn));
  [%expect
    {|
    step
    ((Fox_safetensors (path fixture.safetensors)) (Failure "caller stopped"))
    |}]
;;

let%expect_test "shape and offset integers cannot wrap into the host range" =
  let header dims offsets =
    file
      (sprintf {|{"x":{"dtype":"F32","shape":[%s],"data_offsets":[%s]}}|} dims offsets)
      ~payload:"0000"
  in
  reject (header "46116860184273879041" "0,4");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors integer exceeds the host range"))
    |}];
  reject (header "1" "46116860184273879040,46116860184273879044");
  [%expect
    {|
    ((Fox_safetensors (path fixture.safetensors))
     (Invalid_argument "SafeTensors integer exceeds the host range"))
    |}];
  with_file (file {|{"__metadata__":{"step":"46116860184273879044"}}|}) ~f:(fun path ->
    let { Fox_safetensors.metadata; tensors = _ } = Fox_safetensors.load_exn path in
    print_s [%sexp (metadata : string String.Map.t)]);
  [%expect {| ((step 46116860184273879044)) |}]
;;
