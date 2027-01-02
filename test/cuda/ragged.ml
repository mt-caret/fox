open! Core
open! Fox_core

let%fox push
  ~(input :
      expert_ids:(Value.t[@shape [ rows ]])
      * weight:(Value.t[@shape [ experts; inputs; outputs ]])
      * (Value.t[@shape [ rows; 1; inputs ]]))
  ~(primal : (Value.t[@shape [ rows; 1; outputs ]]))
  ~(tangent :
      expert_ids:(Value.t[@shape [ rows ]])
      * weight:(Value.t[@shape [ experts; inputs; outputs ]])
      * (Value.t[@shape [ rows; 1; inputs ]]))
  : (Value.t[@shape [ rows; 1; outputs ]])
  =
  let _ = primal in
  let ~expert_ids, ~weight, x = input in
  let ~expert_ids:_, ~weight:dw, dx = tangent in
  let project = (Fox_nn.Moe.ragged_linear [@fox]) ~expert_ids in
  Value.add (project ~weight dx) (project ~weight:dw x)
;;

let custom = Fox.custom_jvp Fox_nn.Moe.ragged_linear ~tangent:push

let%fox differentiate
  ~(implementation : ([ `Dense | `Ragged | `Custom ][@static]))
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
    match implementation with
    | `Dense -> (Fox_nn.Moe.linear [@fox]) ~expert_ids ~weight x
    | `Ragged -> (Fox_nn.Moe.ragged_linear [@fox]) ~expert_ids ~weight x
    | `Custom -> (custom [@fox]) ~expert_ids ~weight x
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
  let compile implementation =
    let run = Fox.jit ~client ~result:`Host (differentiate ~implementation) in
    fun ~expert_ids -> run ~expert_ids ~weight ~x ~dy ~dx ~dw
  in
  let tiled = compile `Dense in
  let projections = [ compile `Ragged; compile `Custom ] in
  let run ids =
    let expert_ids = Value.indices ids in
    let ~output:y, ~d_input:dx, ~d_weight:dw, ~tangent:t = tiled ~expert_ids in
    List.iter projections ~f:(fun project ->
      let ~output, ~d_input, ~d_weight, ~tangent = project ~expert_ids in
      compare "projection" ~expected:y ~actual:output;
      compare "input gradient" ~expected:dx ~actual:d_input;
      compare "weight gradient" ~expected:dw ~actual:d_weight;
      compare "JVP" ~expected:t ~actual:tangent)
  in
  (* Runs of 1, 32 and 38 cross both sides of a row tile boundary. Reuse the executable
     with all rows in expert 2, leaving empty groups on either side. *)
  run
    (Iarray.init rows ~f:(fun i -> if i < 1 then 0 else if i < 33 then 2 else experts - 1));
  run (Iarray.init rows ~f:(fun _ -> 2))
;;

let run client =
  check client ~bf16:false ~experts:4 ~inputs:32 ~outputs:48;
  check client ~bf16:true ~experts:4 ~inputs:32 ~outputs:48;
  check client ~bf16:true ~experts:4 ~inputs:128 ~outputs:64;
  (* Multiple tiles along both axes of each Bfloat16 weight gradient. *)
  check client ~bf16:true ~experts:64 ~inputs:256 ~outputs:128
;;
