open! Core
open! Expect_test_helpers_core
open! Fox_core
module Transfers = Fox_jit.Transfers

let count_compilations output =
  String.split_lines output |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
;;

let%expect_test "feeding back a scalar result reuses the first executable by default" =
  let%fox update ~(rate : (Value.t[@shape []])) (state : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.add state rate
  in
  let transfers = Transfers.create () in
  let run = Fox.jit ~print_hlo:true ~transfers update in
  let first = run ~rate:(Value.of_float 1.) (Value.of_float 2.) in
  assert (Fox_jit.is_device first);
  let second = run ~rate:(Value.of_float 4.) first in
  Fox_jit.release first;
  let compilations = count_compilations [%expect.output] in
  print_s [%message (compilations : int) (transfers : Transfers.t)];
  print_s [%message (second : Value.t)];
  Fox_jit.release second;
  [%expect
    {|
    ((compilations 1)
     (transfers (
       (uploads             3)
       (downloads           0)
       (uploaded_elements   3)
       (downloaded_elements 0)
       (donations           0))))
    (second (Tensor 7 Float))
    |}]
;;

let%expect_test "interleaved scalar precisions use one upload per group on cache hits" =
  let transfers = Transfers.create () in
  let%fox differences
    ~(left32 : (Value.t[@shape []]))
    ~(left64 : (Value.t[@shape []]))
    ~(right32 : (Value.t[@shape []]))
    ~(right64 : (Value.t[@shape []]))
    : single:(Value.t[@shape []]) * double:(Value.t[@shape []])
    =
    ~single:(Value.sub left32 right32), ~double:(Value.sub left64 right64)
  in
  let run =
    Fox.jit ~pack_scalars:true ~print_hlo:true ~result:`Host ~transfers differences
  in
  let show ~left32 ~left64 ~right32 ~right64 =
    let ~single, ~double =
      run
        ~left32:(Value.of_float32 left32)
        ~left64:(Value.of_float left64)
        ~right32:(Value.of_float32 right32)
        ~right64:(Value.of_float right64)
    in
    let compilations = count_compilations [%expect.output] in
    print_s [%message (compilations : int) (single : Value.t) (double : Value.t)]
  in
  (* Narrowing the first Float operand to Float32 would lose this difference. *)
  show ~left32:3.s ~left64:16_777_217. ~right32:5.s ~right64:16_777_216.;
  [%expect
    {|
    ((compilations 1)
     (single (Tensor -2 Float32))
     (double (Tensor 1  Float)))
    |}];
  show ~left32:9.s ~left64:0.25 ~right32:3.s ~right64:0.75;
  print_s [%sexp (transfers : Transfers.t)];
  [%expect
    {|
    ((compilations 0)
     (single (Tensor 6    Float32))
     (double (Tensor -0.5 Float)))
    ((uploads             4)
     (downloads           4)
     (uploaded_elements   8)
     (downloaded_elements 4)
     (donations           0))
    |}]
;;

let%expect_test "a resident scalar is never downloaded for packing, including on donation"
  =
  let transfers = Transfers.create () in
  let%fox affine
    ~(scale : (Value.t[@shape []]))
    ~(bias : (Value.t[@shape []]))
    (x : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.O.((x * scale) + bias)
  in
  let donate = ref false in
  let run =
    Fox.jit
      ~transfers
      ~pack_scalars:true
      ~donate:(fun (~scale:_, ~bias:_, x) -> if !donate then [ x ] else [])
      affine
  in
  let show x =
    let uploads = Transfers.uploads transfers in
    let elements = Transfers.uploaded_elements transfers in
    let downloads = Transfers.downloads transfers in
    let result = run ~scale:(Value.of_float 3.) ~bias:(Value.of_float 1.) x in
    let new_uploads = Transfers.uploads transfers - uploads in
    let new_elements = Transfers.uploaded_elements transfers - elements in
    let downloads = Transfers.downloads transfers - downloads in
    let resident = Fox_jit.is_device x in
    print_s
      [%message
        (resident : bool)
          (new_uploads : int)
          (new_elements : int)
          (downloads : int)
          (result : Value.t)];
    Fox_jit.release result
  in
  show (Value.of_float 2.);
  [%expect
    {|
    ((resident     false)
     (new_uploads  1)
     (new_elements 3)
     (downloads    0)
     (result (Tensor 7 Float)))
    |}];
  let device = Fox_jit.device_put ~transfers (Value.of_float 4.) in
  show device;
  [%expect
    {|
    ((resident     true)
     (new_uploads  1)
     (new_elements 2)
     (downloads    0)
     (result (Tensor 13 Float)))
    |}];
  donate := true;
  show device;
  [%expect
    {|
    ((resident     true)
     (new_uploads  1)
     (new_elements 2)
     (downloads    0)
     (result (Tensor 13 Float)))
    |}];
  require_does_raise (fun () -> Fox_jit.block_until_ready device);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  donate := false;
  show (Value.of_float 5.);
  [%expect
    {|
    ((resident     false)
     (new_uploads  1)
     (new_elements 3)
     (downloads    0)
     (result (Tensor 16 Float)))
    |}]
;;

let%expect_test "a donor after packed scalars stays distinct from a captured buffer" =
  let transfers = Transfers.create () in
  let upload xs =
    Value.of_tensor (Tensor.of_list Float xs) |> Fox_jit.device_put ~transfers
  in
  let offset = upload [ 2.; 5. ] in
  let%fox update
    ~(scale : (Value.t[@shape []]))
    ~(bias : (Value.t[@shape []]))
    (weights : (Value.t[@shape [ 2 ]]))
    : (Value.t[@shape [ 2 ]])
    =
    let fill x = Value.broadcast x ~dims:(Value.dims weights) in
    Value.O.((weights * fill scale) + fill bias + offset)
  in
  let run =
    Fox.jit
      ~pack_scalars:true
      ~transfers
      ~donate:(fun (~scale:_, ~bias:_, weights) -> [ weights ])
      update
  in
  let weights = upload [ 1.; 3. ] in
  let next = run ~scale:(Value.of_float 4.) ~bias:(Value.of_float 1.) weights in
  require_does_raise (fun () -> Fox_jit.block_until_ready weights);
  [%expect {| (Invalid_argument "Fox: device value has been donated") |}];
  Fox_jit.block_until_ready offset;
  print_s [%sexp (transfers : Transfers.t)];
  print_s [%message (next : Value.t)];
  List.iter [ next; offset ] ~f:Fox_jit.release;
  [%expect
    {|
    ((uploads             3)
     (downloads           0)
     (uploaded_elements   6)
     (downloaded_elements 0)
     (donations           1))
    (next (Tensor (7 18) (dims (2)) (type_ Float)))
    |}]
;;

let%expect_test "profiling a bfloat16 upload preserves distinct bits" =
  let transfers = Transfers.create ~measure_uploads:true () in
  let%fox swap ~(first : (Value.t[@shape []])) ~(second : (Value.t[@shape []]))
    : left:(Value.t[@shape []]) * right:(Value.t[@shape []])
    =
    ~left:second, ~right:first
  in
  let of_bits bits = Value.of_bfloat16 (Bfloat16.of_bits_exn bits) in
  let bits x = Bfloat16.to_bits (Value.to_bfloat16_exn x) in
  let ~left, ~right =
    Fox.jit
      ~pack_scalars:true
      ~transfers
      ~result:`Host
      swap
      ~first:(of_bits 0x8000)
      ~second:(of_bits 0x3f81)
  in
  print_s
    [%message
      (bits left : int) (bits right : int) ~uploads:(Transfers.uploads transfers : int)];
  let elapsed = Option.value_exn (Transfers.last_upload transfers) in
  assert (Time_ns.Span.(elapsed >= zero));
  assert (Option.is_none (Transfers.last_upload (Transfers.create ())));
  [%expect
    {|
    (("bits left"  16257)
     ("bits right" 32768)
     (uploads      1))
    |}]
;;

let%expect_test "mixed scalar placements fall back to one shared unpacked layout" =
  let%fox total
    ~(a : (Value.t[@shape []]))
    ~(b : (Value.t[@shape []]))
    ~(c : (Value.t[@shape []]))
    ~(d : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.O.(a + b + c + d)
  in
  let transfers = Transfers.create () in
  let run = Fox.jit ~pack_scalars:true ~transfers ~print_hlo:true ~result:`Host total in
  let host = Value.of_float 1. in
  let device = Fox_jit.device_put ~transfers (Value.of_float 2.) in
  let check mask =
    let arg i = if mask land (1 lsl i) = 0 then host else device in
    let y = run ~a:(arg 0) ~b:(arg 1) ~c:(arg 2) ~d:(arg 3) in
    [%test_eq: float] (Value.to_float_exn y) (Float.of_int (4 + Int.popcount mask))
  in
  Exn.protect
    ~finally:(fun () -> Fox_jit.release device)
    ~f:(fun () ->
      (* Try all placements with at least two host scalars before testing the rest. *)
      for count = 0 to 4 do
        for mask = 0 to 15 do
          if Int.popcount mask = count then check mask
        done
      done;
      for mask = 0 to 15 do
        check mask
      done);
  let compilations = count_compilations [%expect.output] in
  print_s [%message (compilations : int)];
  (* Only the results should be downloaded. Previously compiled layouts stay packed. *)
  print_s [%sexp (transfers : Transfers.t)];
  [%expect
    {|
    (compilations 9)
    ((uploads             37)
     (downloads           32)
     (uploaded_elements   65)
     (downloaded_elements 32)
     (donations           0))
    |}]
;;
