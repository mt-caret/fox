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
let pattern ~modulus ~dims ~scale =
  Tensor.init Bfloat16 ~dims ~f:(fun index ->
    let code = Iarray.fold index ~init:3 ~f:(fun code i -> ((code * 13) + i) % modulus) in
    Bfloat16.of_float (Float.of_int (code - (modulus / 2)) *. scale))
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

let boundary_bias ~channels =
  let values = [: 14.9375; 15.; 15.0625; 14.875 :] in
  Tensor.init Bfloat16 ~dims:[: channels :] ~f:(fun index ->
    Bfloat16.of_float values.:(index.:(0) % Iarray.length values))
  |> Value.of_tensor
;;

let check ?(batch = 4) ?(bounded = false) client ~channels layer =
  let samples = pattern ~modulus:19 in
  let x = samples ~dims:[: batch; 2048; 512 :] ~scale:0x1p-6 in
  let weight = samples ~dims:[: channels; 512 :] ~scale:0x1p-10 in
  let bias =
    match bounded with
    | false -> samples ~dims:[: channels :] ~scale:0x1p-8
    | true -> boundary_bias ~channels
  in
  (* Vary the cotangent across tokens and channels so a missing multiplication or a
     permutation of its entries changes the gradients. *)
  let scale = if bounded then 0x1p-10 else 0x1p-4 in
  let cotangents = samples ~dims:[: batch; 2048; channels :] ~scale in
  let run ~fp8_gradients =
    let apply = Fox.jit ~client ~fp8_gradients ~result:`Host (Fox.vjp layer) in
    let ~value:_, ~cotangent = apply ~weight ~bias x ~cotangents in
    cotangent
  in
  let ~weight:dw, ~bias:db, dx = run ~fp8_gradients:`Default in
  let ~weight:dw', ~bias:db', dx' = run ~fp8_gradients:`Packed in
  compare_gradient "input" ~expected:dx ~actual:dx';
  compare_gradient "weight" ~expected:dw ~actual:dw';
  compare_gradient "bias" ~expected:db ~actual:db'
;;

let%fox mlp
  ~(contraction : ([ `Bfloat16 | `Fp8 ][@static]))
  ~(up : (Value.t[@shape [ hidden; width ]]))
  ~(up_bias : (Value.t[@shape [ hidden ]]))
  ~(down : (Value.t[@shape [ width; hidden ]]))
  ~(down_bias : (Value.t[@shape [ width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let project ~input_scale ~saturated_input_gradient =
    Fox_nn.fp8_linear
      ~input_scale
      ~weight_scale:512.
      ~gradient_scale:0x1p24
      ~saturated_input_gradient
      ()
  in
  let expand = project ~input_scale:8. ~saturated_input_gradient:`Straight_through in
  let h = (expand [@fox]) ~weight:(Value.transpose up) ~bias:up_bias x in
  let y = (Fox_nn.relu [@fox]) h in
  let weight = Value.transpose (Value.cast down Bfloat16) in
  let square = Value.mul y y in
  match contraction with
  | `Fp8 ->
    let contract = project ~input_scale:2. ~saturated_input_gradient:`Zero in
    (contract [@fox]) ~weight ~bias:down_bias square
  | `Bfloat16 ->
    (Fox_nn.linear ~precision:`Highest () [@fox])
      ~weight
      ~bias:down_bias
      (Value.cast square Bfloat16)
;;

(* Vary the cotangent in both directions, using small integer multiples of powers of two.
   Both the BF16 and E4M3FN contraction products are exactly representable in Float32
   before rounding back to BF16. *)
let check_contraction client ~contraction ~width =
  let channels = 4 * width in
  let values = pattern ~modulus:7 in
  let dims = [: 8; 2048; width :] in
  let x = values ~dims ~scale:0x1p-6 in
  let up = values ~dims:[: channels; width :] ~scale:0x1p-10 in
  (* A Float32 master just above the E4M3FN midpoint 1.0625 rounds to the midpoint in
     Bfloat16. An inserted or removed intermediate rounding changes these codes. *)
  let down =
    let table = [: -3.; -2.; -1.0634765625; 0.; 1.0634765625; 2.; 3. :] in
    Tensor.init Float32 ~dims:[: width; channels :] ~f:(fun i ->
      let code = ((13 * i.:(0)) + i.:(1)) % Iarray.length table in
      Float32.of_float (table.:(code) *. 0x1p-10))
    |> Value.of_tensor
  in
  let up_bias = boundary_bias ~channels in
  let down_bias = values ~dims:[: width :] ~scale:0x1p-7 in
  let cotangents = values ~dims ~scale:0x1p-22 in
  let run fp8_gradients =
    let apply =
      Fox.jit ~client ~fp8_gradients ~result:`Host (Fox.vjp (mlp ~contraction))
    in
    apply ~up ~up_bias ~down ~down_bias x ~cotangents
  in
  let ~value, ~cotangent:(~up, ~up_bias, ~down, ~down_bias, dx) = run `Packed in
  let ~value:y, ~cotangent:(~up:u, ~up_bias:ub, ~down:d, ~down_bias:db, dx') =
    run `Fused
  in
  compare_gradient "output" ~expected:value ~actual:y;
  compare_gradient "input" ~expected:dx ~actual:dx';
  compare_gradient "expansion" ~expected:up ~actual:u;
  compare_gradient "expansion bias" ~expected:up_bias ~actual:ub;
  compare_gradient "contraction bias" ~expected:down_bias ~actual:db;
  let expected = Value.to_typed_tensor_exn Float32 down in
  let actual = Value.to_typed_tensor_exn Float32 d in
  Tensor.Typed.iteri expected ~f:(fun index x ->
    let y = Tensor.Typed.get actual index in
    if not (Float32.equal x y)
    then
      raise_s
        [%message
          "Contraction gradient mismatch"
            (index : int iarray)
            ~expected:(x : Float32.t)
            ~actual:(y : Float32.t)])
;;

let run client =
  match Openxla.Client.cuda_capability client with
  | Some { major = 8; minor = 9 } ->
    check client ~channels:2048 (expansion ~bounded:false);
    check ~bounded:true client ~channels:2048 (expansion ~bounded:true);
    check_contraction client ~contraction:`Fp8 ~width:768;
    check_contraction client ~contraction:`Bfloat16 ~width:512;
    check_contraction client ~contraction:`Bfloat16 ~width:768;
    let table = Fox_nn.Rotary.create ~time:2048 ~depth:64 () in
    check client ~channels:768 (attention table);
    check client ~batch:8 ~channels:768 (attention table);
    let table = Fox_nn.Rotary.create ~time:2048 ~depth:128 () in
    check client ~batch:8 ~channels:1536 (attention table)
  | _ -> ()
;;
