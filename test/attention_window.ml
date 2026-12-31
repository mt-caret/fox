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

let%expect_test "both custom calls carry the same causal window" =
  let t = A.forward ~window:37 (packed ()) in
  let grad = A.backward t ~cotangent:(A.output t) in
  let hlo = Computation.build grad |> Computation.to_hlo_text in
  let fields = [ "custom_call_target="; {|"maskType":|}; {|"slidingWindowLength":|} ] in
  String.split_lines hlo
  |> List.iter ~f:(fun line ->
    String.split line ~on:','
    |> List.iter ~f:(fun field ->
      let field = String.strip field |> String.rstrip ~drop:(Char.equal '}') in
      if List.exists fields ~f:(fun prefix -> String.is_prefix field ~prefix)
      then print_endline field));
  [%expect
    {|
    custom_call_target="__cudnn$fmhaPackedSoftmax"
    "maskType":"CAUSAL"
    "slidingWindowLength":37
    custom_call_target="__cudnn$fmhaPackedSoftmaxBackward"
    "maskType":"CAUSAL"
    "slidingWindowLength":37
    |}]
;;
