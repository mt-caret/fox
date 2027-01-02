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

let show_config grad =
  let hlo = Computation.build grad |> Computation.to_hlo_text in
  let fields = [ "custom_call_target="; {|"maskType":|}; {|"slidingWindowLength":|} ] in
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
