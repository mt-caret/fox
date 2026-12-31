open! Core
open! Ox
open! Fox_core

let%fox expansion
  ~(bounded : (bool[@static]))
  ~(weight : (Value.t[@shape [ channels; width ]]))
  ~(bias : (Value.t[@shape [ channels ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; channels ]])
  =
  let project =
    Fox_nn.fp8_linear ~input_scale:8. ~weight_scale:512. ~gradient_scale:2048. ()
  in
  let h = (project [@fox]) ~weight:(Value.transpose weight) ~bias x in
  let y = (Fox_nn.relu [@fox]) h in
  let square = Value.mul y y in
  match bounded with
  | false -> square
  | true ->
    (* Reproduce the contraction's gate on the square so the VJP receives a nonuniform
       gradient on both sides of the FP8 saturation boundary. *)
    let square = Value.cast square Bfloat16 in
    let scaled = Value.scale (Value.cast square Float32) 2. in
    let limit =
      Value.broadcast (Value.scalar_like scaled 448.) ~dims:(Value.dims scaled)
    in
    Value.select
      ~mask:(Value.gt (Value.maximum scaled (Value.neg scaled)) limit)
      ~on_true:(Value.broadcast (Value.scalar_like square 0.) ~dims:(Value.dims square))
      ~on_false:square
;;

let%fox attention
  (table : (Fox_nn.Rotary.t[@static]))
  ~(weight : (Value.t[@shape [ channels; width ]]))
  ~(bias : (Value.t[@shape [ channels ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; channels ]])
  =
  let project =
    Fox_nn.fp8_linear ~input_scale:56. ~weight_scale:512. ~gradient_scale:64. ()
  in
  let dims = Value.dims x in
  let channels = (Value.dims bias).:(0) in
  let heads = 4 in
  let depth = channels / (3 * heads) in
  (project [@fox]) ~weight:(Value.transpose weight) ~bias x
  |> Value.reshape ~dims:[: dims.:(0); dims.:(1); 3; heads; depth :]
  |> (Fox_nn.Rotary.fused_qkv ~eps:0x1p-23 ~query_scale:1.25 table [@fox])
  |> Value.reshape ~dims:[: dims.:(0); dims.:(1); channels :]
;;

(* Small binary fractions for reproducible comparisons. Outside these fixtures, the two
   Float32 bias reductions can differ in their rounding. *)
let samples ~dims ~scale =
  Tensor.init Bfloat16 ~dims ~f:(fun index ->
    let code = Iarray.fold index ~init:3 ~f:(fun code i -> ((code * 13) + i) % 19) in
    Bfloat16.of_float (Float.of_int (code - 9) *. scale))
  |> Value.of_tensor
;;

let compare_gradient name ~expected ~actual =
  let expected = Value.to_typed_tensor_exn Bfloat16 expected in
  let actual = Value.to_typed_tensor_exn Bfloat16 actual in
  Tensor.Typed.iteri expected ~f:(fun index x ->
    let y = Tensor.Typed.get actual index in
    if Bfloat16.to_bits x <> Bfloat16.to_bits y
    then
      raise_s
        [%message
          "Packed FP8 gradient mismatch"
            (name : string)
            (index : int iarray)
            ~expected:(x : Bfloat16.t)
            ~actual:(y : Bfloat16.t)])
;;

let check ?(batch = 4) ?(bounded = false) client ~channels layer =
  let x = samples ~dims:[: batch; 2048; 512 :] ~scale:0x1p-6 in
  let weight = samples ~dims:[: channels; 512 :] ~scale:0x1p-10 in
  let bias =
    match bounded with
    | false -> samples ~dims:[: channels :] ~scale:0x1p-8
    | true ->
      let values = [: 14.9375; 15.; 15.0625; 14.875 :] in
      Tensor.init Bfloat16 ~dims:[: channels :] ~f:(fun index ->
        Bfloat16.of_float values.:(index.:(0) % Iarray.length values))
      |> Value.of_tensor
  in
  (* Vary the cotangent across tokens and channels so a missing multiplication or a
     permutation of its entries changes the gradients. *)
  let scale = if bounded then 0x1p-10 else 0x1p-4 in
  let cotangents = samples ~dims:[: batch; 2048; channels :] ~scale in
  let run ~pack_fp8_gradients =
    let apply = Fox.jit ~client ~pack_fp8_gradients ~result:`Host (Fox.vjp layer) in
    let ~value:_, ~cotangent = apply ~weight ~bias x ~cotangents in
    cotangent
  in
  let ~weight:dw, ~bias:db, dx = run ~pack_fp8_gradients:false in
  let ~weight:dw', ~bias:db', dx' = run ~pack_fp8_gradients:true in
  compare_gradient "input" ~expected:dx ~actual:dx';
  compare_gradient "weight" ~expected:dw ~actual:dw';
  compare_gradient "bias" ~expected:db ~actual:db'
;;

let run client =
  match Openxla.Client.cuda_capability client with
  | Some { major = 8; minor = 9 } ->
    check client ~channels:2048 (expansion ~bounded:false);
    check ~bounded:true client ~channels:2048 (expansion ~bounded:true);
    let table = Fox_nn.Rotary.create ~time:2048 ~depth:64 () in
    check client ~channels:768 (attention table);
    check client ~batch:8 ~channels:768 (attention table);
    let table = Fox_nn.Rotary.create ~time:2048 ~depth:128 () in
    check client ~batch:8 ~channels:1536 (attention table)
  | _ -> ()
;;
