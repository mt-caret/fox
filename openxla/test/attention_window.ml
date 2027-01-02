open! Core
open! Ox
open! Expect_test_helpers_core
open Openxla
module A = Op.Cudnn_attention

let packed () =
  Backend.load "../native/libopenxla.so";
  let builder = Builder.create "band" in
  let shape = Shape.create_iarray BF16 [: 2; 128; 3; 6; 64 :] in
  Op.parameter builder ~index:0 shape
;;

let%expect_test "the window is positive and does not change packed attention shapes" =
  let qkv = packed () in
  require_does_raise (fun () -> A.forward ~window:0 qkv);
  [%expect {| (Invalid_argument "Openxla: attention window must be positive") |}];
  require_does_raise (fun () -> A.forward ~window:(-1) qkv);
  [%expect {| (Invalid_argument "Openxla: attention window must be positive") |}];
  let describe ~window =
    let t = A.forward ~window qkv in
    let cotangent = A.output t in
    let grad = A.backward t ~cotangent in
    let show op = Op.shape op |> Shape.to_string in
    print_s [%message "" ~output:(show cotangent : string) ~gradient:(show grad : string)]
  in
  describe ~window:1;
  [%expect {|
    ((output   bf16[2,128,6,64])
     (gradient bf16[2,128,3,6,64]))
    |}];
  (* A request wider than the input is still full attention, even if [window] does not fit
     the int32 field in the cuDNN configuration. *)
  describe ~window:Int.max_value;
  [%expect {|
    ((output   bf16[2,128,6,64])
     (gradient bf16[2,128,3,6,64]))
    |}]
;;

let show_config ?(packed = false) grad =
  let hlo = Computation.build grad |> Computation.to_hlo_text in
  let fields = [ "custom_call_target="; {|"maskType":|}; {|"slidingWindowLength":|} ] in
  let fields =
    match packed with
    | false -> fields
    | true ->
      let sorts =
        String.split_lines hlo |> List.count ~f:(String.is_substring ~substring:" sort(")
      in
      print_s [%message (sorts : int)];
      {|"maxSegPerBatch":|} :: fields
  in
  String.split_lines hlo
  |> List.iter ~f:(fun line ->
    String.split line ~on:','
    |> List.iter ~f:(fun field ->
      let field = String.strip field |> String.rstrip ~drop:(Char.equal '}') in
      if List.exists fields ~f:(fun prefix -> String.is_prefix field ~prefix)
      then print_endline field))
;;

let%expect_test "both custom calls carry the same causal window" =
  let t = A.forward ~window:37 (packed ()) in
  show_config (A.backward t ~cotangent:(A.output t));
  [%expect
    {|
    custom_call_target="__cudnn$fmhaPackedSoftmax"
    "maskType":"CAUSAL"
    "slidingWindowLength":37
    custom_call_target="__cudnn$fmhaPackedSoftmaxBackward"
    "maskType":"CAUSAL"
    "slidingWindowLength":37
    |}];
  let module S = A.Separate in
  let builder = Builder.create "grouped_window" in
  let input ~index heads =
    Op.parameter builder ~index (Shape.create_iarray BF16 [: 2; 17; heads; 64 :])
  in
  let t =
    S.forward
      ~window:5
      ~query:(input ~index:0 6)
      ~key:(input ~index:1 2)
      ~value:(input ~index:2 2)
      ()
  in
  let ~query, ~key:_, ~value:_ = S.backward t ~cotangent:(S.output t) in
  show_config query;
  [%expect
    {|
    custom_call_target="__cudnn$fmhaSoftmax"
    "maskType":"CAUSAL"
    "slidingWindowLength":5
    custom_call_target="__cudnn$fmhaSoftmaxBackward"
    "maskType":"CAUSAL"
    "slidingWindowLength":5
    |}]
;;

let%expect_test "the two layout sorts are shared by packed forward and backward" =
  let module S = A.Separate in
  let builder = Builder.create "document_window" in
  let input ~index heads =
    Op.parameter builder ~index (Shape.create_iarray BF16 [: 2; 17; heads; 64 :])
  in
  let starts = Op.parameter builder ~index:3 (Shape.create_iarray Pred [: 2; 17 :]) in
  let segments = A.Segments.create ~slots_per_row:3 starts in
  let t =
    S.forward
      ~window:5
      ~segments
      ~query:(input ~index:0 6)
      ~key:(input ~index:1 2)
      ~value:(input ~index:2 2)
      ()
  in
  let ~query:_, ~key, ~value:_ = S.backward t ~cotangent:(S.output t) in
  show_config ~packed:true key;
  [%expect
    {|
    (sorts 2)
    custom_call_target="__cudnn$fmhaSoftmax"
    "maskType":"PADDING_CAUSAL"
    "maxSegPerBatch":3
    "slidingWindowLength":5
    custom_call_target="__cudnn$fmhaSoftmaxBackward"
    "maskType":"PADDING_CAUSAL"
    "maxSegPerBatch":3
    "slidingWindowLength":5
    |}]
;;

let%expect_test "each gradient follows its projection, including a shared KV head" =
  let module S = A.Separate in
  Backend.load "../native/libopenxla.so";
  let describe ~heads ~kv_heads =
    let builder = Builder.create "grouped" in
    let input ~index heads =
      Op.parameter builder ~index (Shape.create_iarray BF16 [: 2; 17; heads; 64 :])
    in
    let t =
      S.forward
        ~window:Int.max_value
        ~query:(input ~index:0 heads)
        ~key:(input ~index:1 kv_heads)
        ~value:(input ~index:2 kv_heads)
        ()
    in
    let output = S.output t in
    let ~query, ~key, ~value = S.backward t ~cotangent:output in
    print_s
      [%sexp
        (List.map [ output; query; key; value ] ~f:(fun op ->
           Shape.to_string (Op.shape op))
         : string list)]
  in
  describe ~heads:6 ~kv_heads:2;
  [%expect {| (bf16[2,17,6,64] bf16[2,17,6,64] bf16[2,17,2,64] bf16[2,17,2,64]) |}];
  describe ~heads:6 ~kv_heads:1;
  [%expect {| (bf16[2,17,6,64] bf16[2,17,6,64] bf16[2,17,1,64] bf16[2,17,1,64]) |}];
  require_does_raise (fun () -> describe ~heads:5 ~kv_heads:2);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Query and key must agree on batch, time and depth, with a multiple of the key heads\")") |}];
  require_does_raise (fun () -> describe ~heads:1 ~kv_heads:0);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Expected nonempty BF16 or F16 [batch, time, heads, depth] with matching key and value shapes\")") |}]
;;

let%expect_test "the native builder checks projection types, layouts and cotangents" =
  let module S = A.Separate in
  Backend.load "../native/libopenxla.so";
  let builder = Builder.create "grouped_checks" in
  let index = ref 0 in
  let x ?(builder = builder) ?(kind = Element_type.F16) ?(time = 8) ?(depth = 32) heads =
    let index =
      let i = !index in
      Int.incr index;
      i
    in
    Op.parameter builder ~index (Shape.create_iarray kind [: 1; time; heads; depth :])
  in
  let query = x 4 in
  let key = x 2 in
  let value = x 2 in
  require_does_raise (fun () -> S.forward ~query ~key ~value:(x ~kind:BF16 2) ());
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Expected nonempty BF16 or F16 [batch, time, heads, depth] with matching key and value shapes\")") |}];
  require_does_raise (fun () -> S.forward ~query:(x ~time:9 4) ~key ~value ());
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Query and key must agree on batch, time and depth, with a multiple of the key heads\")") |}];
  require_does_raise (fun () ->
    let x = x ~depth:31 1 in
    S.forward ~query:x ~key:x ~value:x ());
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Attention depth must be a multiple of 8 up to 128\")") |}];
  require_does_raise (fun () ->
    S.forward ~query ~key ~value:(x ~builder:(Builder.create "other") 2) ());
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Attention operands belong to different builders\")") |}];
  let t = S.forward ~query ~key ~value () in
  require_does_raise (fun () -> S.backward t ~cotangent:key);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Incompatible attention operand shape or type\")") |}];
  let x = x ~time:1 1 in
  let t = S.forward ~query:x ~key:x ~value:x () in
  require_does_raise (fun () -> S.backward t ~cotangent:x);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: cuDNN attention backward requires at least two time steps. Use unfused attention for a single time step.\")") |}]
;;

let%expect_test "one executable handles changing boundaries, padding slots and overflow" =
  let module S = A.Segments in
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let builder = Builder.create "document_layout" in
  let input = Op.parameter builder ~index:0 (Shape.create_iarray Pred [: 2; 5 :]) in
  let t = S.create ~slots_per_row:2 input in
  let exe =
    Computation.tuple_iarray [: S.lengths t; S.offsets t; S.overflow t :]
    |> Executable.compile client
  in
  let show ~first ~second =
    let mask =
      Bigarray.Genarray.init Bigarray.char Bigarray.c_layout [| 2; 5 |] (fun i ->
        let starts = if i.(0) = 0 then first else second in
        if List.mem starts i.(1) ~equal:Int.equal then '\001' else '\000')
    in
    let display index buffer =
      match index with
      | 2 ->
        let flag = Buffer.to_bigarray buffer ~kind:Bigarray.char in
        let overflow = Char.equal (Bigarray.Genarray.get flag [||]) '\001' in
        print_s [%message (overflow : bool)]
      | _ ->
        let a =
          Buffer.to_bigarray buffer ~kind:Bigarray.int32 |> Bigarray.array1_of_genarray
        in
        let xs = List.init (Bigarray.Array1.dim a) ~f:(Bigarray.Array1.get a) in
        print_s [%sexp (xs : int32 list)]
    in
    ignore
      (Executable.run_map
         exe
         ~inputs:(fun scope -> exclave_ [: Buffer.of_bigarray_in scope client mask :])
         ~f:display
       : unit iarray)
  in
  show ~first:[] ~second:[ 0 ];
  [%expect {|
    (5 5 0 0)
    (0 5 10 10 10)
    (overflow false)
    |}];
  show ~first:[ 0; 1; 4 ] ~second:[];
  [%expect {|
    (1 3 1 5)
    (0 1 4 5 10)
    (overflow false)
    |}];
  show ~first:[ 1; 4 ] ~second:[ 2 ];
  [%expect {|
    (1 3 1 5)
    (0 1 4 5 10)
    (overflow true)
    |}]
;;

let%expect_test "segments check capacity, dtype, batch, time and offset width" =
  let module S = A.Segments in
  Backend.load "../native/libopenxla.so";
  let builder = Builder.create "segment_checks" in
  let input ~index kind dims =
    Op.parameter builder ~index (Shape.create_iarray kind dims)
  in
  let starts = input ~index:0 Pred [: 2; 8 :] in
  require_does_raise (fun () -> S.create ~slots_per_row:1 starts);
  [%expect
    {|
    (Invalid_argument
     "Openxla: segmented attention needs at least two slots per row")
    |}];
  require_does_raise (fun () -> S.create ~slots_per_row:9 starts);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Use between two and time slots per row and at most INT32_MAX/2 tokens\")") |}];
  require_does_raise (fun () -> S.create ~slots_per_row:2 (input ~index:1 S32 [: 2; 8 :]));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Segment starts must be a nonempty Pred [batch, time]\")") |}];
  let segments = S.create ~slots_per_row:3 starts in
  let forward x = A.Separate.forward ~segments ~query:x ~key:x ~value:x () in
  require_does_raise (fun () -> forward (input ~index:2 BF16 [: 2; 7; 1; 8 :]));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Segment starts and projections must agree on batch and time\")") |}];
  require_does_raise (fun () -> forward (input ~index:3 BF16 [: 2; 8; 1048576; 128 :]));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Segmented attention element offsets must fit in S32\")") |}]
;;
