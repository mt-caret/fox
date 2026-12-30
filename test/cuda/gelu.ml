open! Core
open! Fox_core

let%fox expand
  ~(weight : (Value.t[@shape [ width; expanded ]]))
  (x : (Value.t[@shape [ batch; width ]]))
  : (Value.t[@shape [ batch; expanded ]])
  =
  (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight x |> (Fox_nn.gelu_tanh [@fox])
;;

(* Cover every BF16 bit pattern. The odd stride also shows each possible cotangent once.
   Use the ordinary small-array lowering as the reference. Expand on device, download only
   the first row of either result. *)
let check_exact client =
  let%fox broadcast ~(rows : (int[@static])) (x : (Value.t[@shape [ 65536 ]]))
    : (Value.t[@shape [ rows; 65536 ]])
    =
    Value.broadcast x ~dims:[: rows; 65536 :]
  in
  let%fox activate (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) = Value.gelu x in
  let%fox row (x : (Value.t[@shape [ rows; 65536 ]])) : (Value.t[@shape [ 1; 65536 ]]) =
    Value.slice x ~dim:0 ~start:0 ~stop:1
  in
  let first = Fox.jit ~client ~result:`Host row in
  let vjp = Fox.jit ~client (Fox.vjp activate) in
  let run ~rows =
    let expand = Fox.jit ~client (broadcast ~rows) in
    let init f =
      Tensor.init Bfloat16 ~dims:[: 65536 :] ~f:(fun i -> Bfloat16.of_bits_exn (f i.:(0)))
      |> Value.of_tensor
      |> expand
    in
    let input = init Fn.id in
    let cotangents = init (fun i -> ((i * 0x9e37) + 0x4071) land 0xffff) in
    let ~value, ~cotangent = vjp input ~cotangents in
    let read v = Value.to_typed_tensor_exn Bfloat16 (first v) in
    let result = ~y:(read value), ~dx:(read cotangent) in
    List.iter [ input; cotangents; value; cotangent ] ~f:Fox_jit.release;
    result
  in
  let check name ~expected ~actual =
    let bits = Bfloat16.to_bits in
    let nan x = Float.is_nan (Bfloat16.to_float x) in
    Tensor.Typed.iteri expected ~f:(fun index x ->
      let y = Tensor.Typed.get actual index in
      if bits x <> bits y && not (nan x && nan y)
      then
        raise_s
          [%message
            "CUDA GELU changed the result"
              (name : string)
              ~input_bits:(index.:(1) : int)
              ~expected:(bits x : int)
              ~actual:(bits y : int)])
  in
  let ~y:expected_y, ~dx:expected_dx = run ~rows:1 in
  let ~y, ~dx = run ~rows:256 in
  check "output" ~expected:expected_y ~actual:y;
  check "pullback" ~expected:expected_dx ~actual:dx
;;

let run client =
  check_exact client;
  (* With identity input and unit output cotangent, the weight gradient is exactly the
     derivative at each preactivation. In particular this checks the auxiliary output of
     cuBLASLt's GELU_AUX epilogue. *)
  let init ~width f =
    Tensor.init Bfloat16 ~dims:[: 32; width :] ~f:(fun i -> Bfloat16.of_float (f i))
    |> Value.of_tensor
  in
  let x = init ~width:32 (fun i -> if i.:(0) = i.:(1) then 1. else 0.) in
  let weight =
    init ~width:128 (fun i ->
      Float.of_int ((((i.:(0) * 128) + i.:(1)) % 161) - 80) /. 16.)
  in
  let cotangents = init ~width:128 (fun _ -> 1.) in
  let run = Fox.jit ~client ~result:`Host (Fox.vjp expand) in
  let ~value, ~cotangent:(~weight:gradient, _) = run ~weight x ~cotangents in
  let get x = Value.to_typed_tensor_exn Bfloat16 x in
  let y = get value in
  let dy = get gradient in
  Tensor.Typed.iteri (get weight) ~f:(fun index w ->
    let x = Bfloat16.to_float w in
    let k = Float.sqrt (2. /. Float.pi) in
    let t = Float.tanh (k *. (x +. (0.044715 *. x *. x *. x))) in
    let cdf = 0.5 *. (1. +. t) in
    let density = 0.5 *. (1. -. (t *. t)) *. k *. (1. +. (3. *. 0.044715 *. x *. x)) in
    let check name tensor ~expected =
      let actual = Tensor.Typed.get tensor index |> Bfloat16.to_float in
      if not Float.(abs (actual - expected) <= 0.004 + (0.005 * abs expected))
      then
        raise_s
          [%message
            "CUDA tanh GELU"
              (name : string)
              (x : float)
              (expected : float)
              (actual : float)]
    in
    check "value" y ~expected:(x *. cdf);
    check "gradient" dy ~expected:(cdf +. (x *. density)));
  (* Give every row the same preactivation. Multiplying by ones avoids 0 × infinity in the
     forward product. The gradient sums 32 identical derivatives. *)
  let cases = [| -1e20; 1e20; Float.neg_infinity; Float.infinity; Float.nan |] in
  let case i = cases.(i.:(1) % Array.length cases) in
  let x = init ~width:32 (fun _ -> 1.) in
  let weight = init ~width:128 (fun i -> if i.:(0) = 0 then case i else 0.) in
  let ~value, ~cotangent:(~weight:gradient, _) = run ~weight x ~cotangents in
  let y = get value in
  Tensor.Typed.iteri (get gradient) ~f:(fun i dy ->
    let x = case i in
    let slope = if Float.is_nan x then Float.nan else if Float.(x > 0.) then 1. else 0. in
    let check name actual ~expected =
      let expected = Bfloat16.of_float expected in
      if not (Bfloat16.equal expected actual)
      then
        raise_s
          [%message
            "CUDA saturated tanh GELU"
              (name : string)
              (x : float)
              (expected : Bfloat16.t)
              (actual : Bfloat16.t)]
    in
    check "value" (Tensor.Typed.get y i) ~expected:(x *. slope);
    check "gradient" dy ~expected:(32. *. slope))
;;
