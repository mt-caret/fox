open! Core
open! Fox_core

let%fox differentiate
  ~(ragged : (bool[@static]))
  ~(expert_ids : (Value.t[@shape [ rows ]]))
  ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
  ~(x : (Value.t[@shape [ rows; 1; inputs ]]))
  ~(dy : (Value.t[@shape [ rows; 1; outputs ]]))
  ~(dx : (Value.t[@shape [ rows; 1; inputs ]]))
  ~(dw : (Value.t[@shape [ experts; inputs; outputs ]]))
  : output:(Value.t[@shape [ rows; 1; outputs ]])
    * d_input:(Value.t[@shape [ rows; 1; inputs ]])
    * d_weight:(Value.t[@shape [ experts; inputs; outputs ]])
    * tangent:(Value.t[@shape [ rows; 1; outputs ]])
  =
  let%fox projection
    ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
    (x : (Value.t[@shape [ rows; 1; inputs ]]))
    : (Value.t[@shape [ rows; 1; outputs ]])
    =
    match ragged with
    | false -> (Fox_nn.Moe.linear [@fox]) ~expert_ids ~weight x
    | true -> (Fox_nn.Moe.ragged_linear [@fox]) ~expert_ids ~weight x
  in
  let ~value:output, ~cotangent:(~weight:d_weight, d_input) =
    (Fox.vjp projection [@fox]) ~weight x ~cotangents:dy
  in
  let ~value:_, ~tangent =
    (Fox.jvp projection [@fox]) ~weight x ~tangents:(~weight:dw, dx)
  in
  ~output, ~d_input, ~d_weight, ~tangent
;;

let compare name ~expected ~actual =
  let expected = Value.to_tensor_exn expected in
  let actual = Value.to_tensor_exn actual in
  if not (Tensor.allclose expected actual)
  then
    raise_s
      [%message
        "CUDA ragged product mismatch"
          (name : string)
          (expected : Tensor.t)
          (actual : Tensor.t)]
;;

let check client ~bf16 ~experts ~inputs ~outputs =
  let rows = 71 in
  let init dims ~seed =
    (* Products and sums of these small integers are exactly representable. *)
    let t =
      Tensor.init Float32 ~dims ~f:(fun index ->
        let n = Iarray.fold index ~init:seed ~f:(fun n i -> (n * 7) + i) in
        Float32.of_int ((n % 3) - 1))
      |> Value.of_tensor
    in
    if bf16 then eval ~f:(fun () -> Value.cast t Bfloat16) else t
  in
  let x = init [: rows; 1; inputs :] ~seed:0 in
  let weight = init [: experts; inputs; outputs :] ~seed:1 in
  let dy = init [: rows; 1; outputs :] ~seed:2 in
  let dx = init (Value.dims x) ~seed:2 in
  let dw = init (Value.dims weight) ~seed:0 in
  let compile ~ragged =
    let run = Fox.jit ~client ~result:`Host (differentiate ~ragged) in
    fun ~expert_ids -> run ~expert_ids ~weight ~x ~dy ~dx ~dw
  in
  let tiled = compile ~ragged:false in
  let ragged = compile ~ragged:true in
  let run ids =
    let expert_ids = Value.indices ids in
    let ~output, ~d_input, ~d_weight, ~tangent = ragged ~expert_ids in
    let ~output:y, ~d_input:dx, ~d_weight:dw, ~tangent:t = tiled ~expert_ids in
    compare "projection" ~expected:y ~actual:output;
    compare "input gradient" ~expected:dx ~actual:d_input;
    compare "weight gradient" ~expected:dw ~actual:d_weight;
    compare "JVP" ~expected:t ~actual:tangent
  in
  (* Runs of 1, 32 and 38 cross both sides of a row tile boundary. Reuse the executable
     with all rows in expert 2, leaving empty groups on either side. *)
  run
    (Iarray.init rows ~f:(fun i -> if i < 1 then 0 else if i < 33 then 2 else experts - 1));
  run (Iarray.init rows ~f:(fun _ -> 2))
;;

(* A dense reference for a full token batch would gather one matrix per token. Instead,
   each expert receives a few distinct inputs. Evaluate those by ordinary batched matmul
   and repeat the results in the same order as the routed inputs. *)
let%fox compare_products
  ~(expert_ids : (Value.t[@shape [ rows ]]))
  ~(samples : (Value.t[@shape [ rows ]]))
  ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
  ~(x : (Value.t[@shape [ experts; patterns; inputs ]]))
  ~(dy : (Value.t[@shape [ experts; patterns; outputs ]]))
  : projection:(Value.t[@shape []]) * input_gradient:(Value.t[@shape []])
  =
  let samples = Value.reshape samples ~dims:[: (Value.dims samples).:(0); 1 :] in
  let expand x =
    let dims = Value.dims x in
    Value.reshape x ~dims:[: dims.:(0) * dims.:(1); dims.:(2) :]
    |> Value.gather ~dim:0 ~indices:samples
  in
  let%fox project
    ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
    (x : (Value.t[@shape [ rows; 1; inputs ]]))
    : (Value.t[@shape [ rows; 1; outputs ]])
    =
    (Fox_nn.Moe.ragged_linear [@fox]) ~expert_ids ~weight x
  in
  let ~value, ~cotangent:(~weight:_, cotangent) =
    (Fox.vjp project [@fox]) ~weight (expand x) ~cotangents:(expand dy)
  in
  let matches ~expected ~actual =
    Value.eq (expand expected) actual |> fun x -> Value.min (Value.cast x Float32)
  in
  ( ~projection:(matches ~expected:(Value.matmul x weight) ~actual:value)
  , ~input_gradient:(matches
                       ~expected:(Value.matmul dy (Value.transpose weight))
                       ~actual:cotangent) )
;;

let check_products client =
  let patterns = 3 in
  let init ~seed dims =
    Tensor.init Bfloat16 ~dims ~f:(fun index ->
      let n = Iarray.fold index ~init:seed ~f:(fun n i -> (n * 1799) + i) in
      Bfloat16.of_float (Float.of_int ((n * 71 lxor (n lsr 5) % 5) - 2)))
    |> Value.of_tensor
  in
  let x = init ~seed:1 [: 8; patterns; 512 :] in
  let dy = init ~seed:2 [: 8; patterns; 256 :] in
  let weight = init ~seed:3 [: 8; 512; 256 :] in
  let compare = Fox.jit ~client ~result:`Host compare_products in
  let run counts =
    let ids =
      List.concat_mapi counts ~f:(fun expert n -> List.init n ~f:(fun _ -> expert))
      |> Iarray.of_list
    in
    let expert_ids = Value.indices ids in
    let samples =
      Iarray.mapi ids ~f:(fun i e -> (e * patterns) + (i % patterns)) |> Value.indices
    in
    let ~projection, ~input_gradient = compare ~expert_ids ~samples ~weight ~x ~dy in
    let matches v = Float32.equal (Tensor.item_exn Float32 (Value.to_tensor_exn v)) 1.s in
    if not (matches projection && matches input_gradient)
    then
      raise_s
        [%message
          "CUDA grouped products differ from batched matmul"
            (counts : int list)
            (projection : Value.t)
            (input_gradient : Value.t)]
  in
  (* Empty experts, transitions just before and after 128-row tile boundaries, and a
     single active expert at the end of the bank. *)
  run [ 0; 1; 127; 128; 129; 2047; 5107; 8845 ];
  run [ 0; 0; 0; 0; 0; 0; 0; 16_384 ]
;;

let run client =
  check_products client;
  check client ~bf16:false ~experts:4 ~inputs:32 ~outputs:48;
  check client ~bf16:true ~experts:4 ~inputs:32 ~outputs:48;
  check client ~bf16:true ~experts:4 ~inputs:128 ~outputs:64;
  (* Multiple tiles along both axes of each Bfloat16 weight gradient. *)
  check client ~bf16:true ~experts:64 ~inputs:256 ~outputs:128
;;
