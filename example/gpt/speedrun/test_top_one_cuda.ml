open! Core
open! Ox
open! Fox_core
open! Speed_model

let%fox differentiate
  ~(ragged : (bool[@static]))
  ~(router : (Value.t[@shape [ experts; width ]]))
  ~(up : (Value.t[@shape [ experts; hidden; width ]]))
  ~(down : (Value.t[@shape [ experts; hidden; width ]]))
  ~(dy : (Value.t[@shape [ batch; time; width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : delta:(Value.t[@shape [ batch; time; width ]])
    * balance:(Value.t[@shape []])
    * d_router:(Value.t[@shape [ experts; width ]])
    * d_up:(Value.t[@shape [ experts; hidden; width ]])
    * d_down:(Value.t[@shape [ experts; hidden; width ]])
    * dx:(Value.t[@shape [ batch; time; width ]])
  =
  let ~value:(~delta, ~balance), ~cotangent:(~router:d_router, ~up:d_up, ~down:d_down, dx)
    =
    (Fox.vjp (Top_one.apply ~ragged) [@fox])
      ~router
      ~up
      ~down
      x
      ~cotangents:(~delta:dy, ~balance:(Value.of_float ~type_:Float32 0.01))
  in
  ~delta, ~balance, ~d_router, ~d_up, ~d_down, ~dx
;;

let compare_output ~bf16 ~name ~expected ~actual =
  let expected = Value.to_tensor_exn expected in
  let actual = Value.to_tensor_exn actual in
  (* The accelerated Float32 path uses the device's default dot precision. For the BF16
     path these sparse, dyadic test inputs agree exactly. *)
  let agrees () =
    if bf16
    then Tensor.allclose expected actual
    else (
      let expected = Tensor.to_typed_exn Float32 expected in
      let ok = ref true in
      Tensor.Typed.iteri expected ~f:(fun i x ->
        let y = Tensor.get_exn Float32 actual i in
        ok := !ok && Float32.(abs (x - y) <= 1e-6s + (1e-3s * abs x)));
      !ok)
  in
  if not (agrees ())
  then
    raise_s
      [%message
        "Top-one CUDA mismatch" (name : string) (expected : Tensor.t) (actual : Tensor.t)]
;;

let run ~cpu ~cuda ~bf16 =
  let evaluate ~client ~ragged = Fox.jit ~client ~result:`Host (differentiate ~ragged) in
  let reference = evaluate ~client:cpu ~ragged:false in
  let grouped = evaluate ~client:cuda ~ragged:true in
  let init ~dims f = Tensor.init Float32 ~dims ~f |> Value.of_tensor in
  let activation x = if bf16 then eval ~f:(fun () -> Value.cast x Bfloat16) else x in
  let router = init ~dims:[: 4; 32 :] (fun i -> if i.:(0) = i.:(1) then 1.s else 0.s) in
  let bank f =
    init ~dims:[: 4; 48; 32 :] (fun i -> if i.:(1) = i.:(2) then f i.:(0) else 0.s)
  in
  let up = bank (fun _ -> 0.5s) in
  let down = bank (fun e -> Float32.of_float (Float.of_int (e + 1) /. 8.)) in
  let check choose =
    let x =
      init ~dims:[: 1; 9; 32 :] (fun i -> if i.:(2) = choose i.:(1) then 1.s else 0.s)
      |> activation
    in
    let dy = x in
    let ~delta, ~balance, ~d_router, ~d_up, ~d_down, ~dx =
      reference ~router ~up ~down ~dy x
    in
    let ( ~delta:output
        , ~balance:auxiliary
        , ~d_router:router_gradient
        , ~d_up:up_gradient
        , ~d_down:down_gradient
        , ~dx:input_gradient )
      =
      grouped ~router ~up ~down ~dy x
    in
    let check = compare_output ~bf16 in
    check ~name:"output" ~expected:delta ~actual:output;
    check ~name:"balance" ~expected:balance ~actual:auxiliary;
    check ~name:"router" ~expected:d_router ~actual:router_gradient;
    check ~name:"up" ~expected:d_up ~actual:up_gradient;
    check ~name:"down" ~expected:d_down ~actual:down_gradient;
    check ~name:"input" ~expected:dx ~actual:input_gradient
  in
  (* Reuse the same compiled graph with an empty expert and then a single active expert. *)
  check (fun i -> if i % 3 = 1 then 3 else if i = 8 then 1 else 0);
  check (fun _ -> 2)
;;

let () =
  let cpu = Openxla.Client.cpus ~count:1 in
  let cuda =
    Openxla.Client.gpus ~memory_fraction:0.15 ~preallocate:false ~devices:[: 0 :] ()
  in
  run ~cpu ~cuda ~bf16:false;
  run ~cpu ~cuda ~bf16:true
;;
