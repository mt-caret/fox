open! Core
open! Fox_core

let%fox expand
  ~(weight : (Value.t[@shape [ width; expanded ]]))
  (x : (Value.t[@shape [ batch; width ]]))
  : (Value.t[@shape [ batch; expanded ]])
  =
  (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight x |> (Fox_nn.gelu_tanh [@fox])
;;

let run client =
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
