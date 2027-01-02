open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core
module E = Fox_nn.Expert_parallel

module Inputs = struct
  type t =
    { x : Value.t [@shape [ batch; time; width ]]
    ; gates : Value.t [@shape [ batch; time; k ]]
    ; experts : Value.t [@shape [ local; width; outputs ]]
    }
  [@@deriving fox]
end

let%fox differentiate
  (plan : (E.t[@static]))
  ~(indices : (Value.t[@shape [ batch; time; k ]]))
  (params : Inputs.t)
  : value:(Value.t[@shape []]) * gradient:Inputs.t
  =
  let%fox loss ({ Inputs.x; gates; experts } : Inputs.t) : (Value.t[@shape []]) =
    let ~blocks, ~slots, ~dropped:_ = (E.dispatch plan [@fox]) ~indices x in
    Value.matmul blocks experts
    |> (E.combine plan [@fox]) ~slots ~weights:gates
    |> Value.sum
  in
  (Fox.grad_and_value loss [@fox]) params
;;

let floats ~dims values =
  Tensor.of_list Float values |> Tensor.reshape ~dims |> Value.of_tensor
;;

let ids ~time values =
  Value.indices values
  |> Value.to_tensor_exn
  |> Tensor.reshape ~dims:[: 1; time; 2 :]
  |> Value.of_tensor
;;

let flat type_ x =
  let tensor = Value.to_tensor_exn x in
  let n = Tensor.length tensor in
  let flat = Tensor.reshape tensor ~dims:[: n :] |> Tensor.to_typed_exn type_ in
  List.init n ~f:(fun i -> Tensor.Typed.get flat [: i :])
;;

let show_slots (~blocks, ~slots, ~dropped) =
  let blocks = flat Float blocks in
  let slots = flat Int64 slots in
  let dropped = I64.box (Value.to_i64_exn dropped) in
  print_s [%message (blocks : float list) (slots : int64 list) (dropped : int64)]
;;

let show_gradients (~value, ~gradient:({ x; gates; experts } : Inputs.t)) =
  let loss = Value.to_float_exn value in
  let dx = flat Float x
  and dgates = flat Float gates
  and dexperts = flat Float experts in
  print_s
    [%message
      (loss : float) (dx : float list) (dgates : float list) (dexperts : float list)]
;;

let%expect_test "a duplicate fills two slots, and dropped NaN gates contribute zero" =
  let mesh = Mesh.create ~axes:[: "expert", 1 :] ~devices:[: 0 :] in
  let plan = E.create ~axis:(Mesh.axis mesh ~name:"expert") ~experts:2 ~capacity:2 in
  let params =
    { Inputs.x = floats ~dims:[: 1; 3; 1 :] [ 2.; 3.; 5. ]
    ; gates = floats ~dims:[: 1; 3; 2 :] [ 0.25; 0.75; Float.nan; 0.5; 0.5; Float.nan ]
    ; experts = floats ~dims:[: 2; 1; 1 :] [ 1.; 10. ]
    }
  in
  let indices = ids ~time:3 [: 1; 1; 1; 0; 0; 0 :] in
  eval ~f:(fun () -> (E.dispatch plan [@fox]) ~indices params.x) |> show_slots;
  [%expect {| ((blocks (3 5 2 2)) (slots (2 3 4 0 1 4)) (dropped 2)) |}];
  eval ~f:(fun () -> (differentiate plan [@fox]) ~indices params) |> show_gradients;
  [%expect {| ((loss 24) (dx (10 0.5 0.5)) (dgates (20 20 0 3 5 0)) (dexperts (4 2))) |}];
  Fox.jit ~result:`Host (differentiate plan) ~indices params |> show_gradients;
  [%expect {| ((loss 24) (dx (10 0.5 0.5)) (dgates (20 20 0 3 5 0)) (dexperts (4 2))) |}]
;;

let rank_inputs ~rank ~scale =
  let indices, tokens, local =
    if rank = 0
    then [: 2; 0; 1; 2 :], [ 2.; 3. ], [ 1.; 2. ]
    else [: 3; 0; 1; 3 :], [ 5.; 7. ], [ 3.; 4. ]
  in
  let params =
    { Inputs.x = floats ~dims:[: 1; 2; 1 :] (List.map tokens ~f:(fun x -> scale *. x))
    ; gates = floats ~dims:[: 1; 2; 2 :] [ 0.25; 0.75; 0.5; 0.5 ]
    ; experts = floats ~dims:[: 2; 1; 1 :] local
    }
  in
  ~indices:(ids ~time:2 indices), params
;;

(* A dense numerical oracle for a softmax router. Capacity two holds the entire two-token
   source in this case. *)
let%fox soft_loss
  ~(plan : (E.t option[@static]))
  ({ Inputs.x; gates; experts } : Inputs.t)
  : (Value.t[@shape []])
  =
  let ~values:weights, ~indices = Value.top_k (Value.softmax gates ~dim:2) ~k:2 in
  let output =
    match plan with
    | None ->
      let projection = Value.reshape experts ~dims:[: 4; 2 :] |> Value.transpose in
      let scores =
        Value.matmul (Value.reshape x ~dims:[: 4; 2 :]) projection
        |> Value.reshape ~dims:[: 2; 2; 4 :]
        |> Value.take_along_axis ~dim:2 ~indices
      in
      Value.sum ~dims:(`Just [ 2 ]) (Value.mul scores weights)
    | Some plan ->
      let ~blocks, ~slots, ~dropped:_ = (E.dispatch plan [@fox]) ~indices x in
      Value.matmul blocks experts |> (E.combine plan [@fox]) ~slots ~weights
  in
  Value.sum (Value.mul output output)
;;

let soft_router ~client ~axis =
  let inputs =
    { Inputs.x = floats ~dims:[: 2; 2; 2 :] [ 1.; 0.; 0.; 2.; -1.; 3.; 2.; 1. ]
    ; gates =
        floats
          ~dims:[: 2; 2; 4 :]
          [ 1.; 0.; 4.; 2.; 3.; -1.; 0.; 2.; 0.; 2.; 3.; 1.; 4.; 2.; 1.; 0. ]
    ; experts = floats ~dims:[: 4; 2; 1 :] [ 1.; -1.; 0.; 2.; 2.; 1.; 3.; 1. ]
    }
  in
  let partition ~replica ({ Inputs.x; gates; experts } : Inputs.t) =
    let rank = Mesh.Axis.rank axis ~replica in
    let slice v ~size =
      Value.to_tensor_exn v
      |> Tensor.slice ~dim:0 ~start:(rank * size) ~stop:((rank + 1) * size)
      |> Value.of_tensor
    in
    { Inputs.x = slice x ~size:1
    ; gates = slice gates ~size:1
    ; experts = slice experts ~size:2
    }
  in
  let ~value:expected_loss, ~gradient:expected =
    eval ~f:(fun () -> (Fox.grad_and_value (soft_loss ~plan:None) [@fox]) inputs)
  in
  let plan = E.create ~axis ~experts:4 ~capacity:2 in
  let result =
    Fox.pmap
      ~client
      ~result:`Host
      (Fox.grad_and_value (soft_loss ~plan:(Some plan)))
      (Iarray.init 2 ~f:(fun replica -> partition inputs ~replica))
  in
  let losses = Iarray.map result ~f:(fun (~value, ~gradient:_) -> value) in
  let loss = eval ~f:(fun () -> Value.add losses.:(0) losses.:(1)) in
  let same ~expected ~actual =
    Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual)
  in
  print_s
    [%message "Dense top-k" ~loss:(same ~expected:expected_loss ~actual:loss : bool)];
  Iarray.iteri result ~f:(fun replica (~value:_, ~gradient) ->
    let expected = partition ~replica expected in
    print_s
      [%message
        (replica : int)
          ~input:(same ~expected:expected.x ~actual:gradient.x : bool)
          ~logits:(same ~expected:expected.gates ~actual:gradient.gates : bool)
          ~experts:(same ~expected:expected.experts ~actual:gradient.experts : bool)])
;;

let%expect_test "local experts consume each source in rank order and return gradients" =
  let client =
    match Sys.getenv "FOX_TEST_MULTI_GPU" with
    | Some "1" -> Openxla.Client.gpus ~devices:[: 0; 1 :] ~memory_fraction:0.2 ()
    | _ -> Openxla.Client.cpus ~count:2
  in
  let mesh = Mesh.create ~axes:[: "expert", 2 :] ~devices:[: 1; 0 :] in
  let axis = Mesh.axis mesh ~name:"expert" in
  let plan = E.create ~axis ~experts:4 ~capacity:1 in
  let inputs =
    Iarray.init 2 ~f:(fun replica ->
      rank_inputs ~rank:(Mesh.Axis.rank axis ~replica) ~scale:1.)
  in
  let requests = Iarray.map inputs ~f:(fun (~indices, params) -> ~indices, params.x) in
  let dispatch = Fox.pmap ~client ~result:`Host (E.dispatch plan) in
  dispatch requests |> Iarray.iter ~f:show_slots;
  [%expect
    {|
    ((blocks (2 0 0 5))
     (slots  (3 0 1 4))
     (dropped 1))
    ((blocks (2 5 3 7))
     (slots  (2 0 1 4))
     (dropped 1))
    |}];
  Fox.pmap ~client ~result:`Host (differentiate plan) inputs
  |> Iarray.iter ~f:show_gradients;
  [%expect
    {|
    ((loss 15.75) (dx (1.75 1)) (dgates (20 5 14 0)) (dexperts (0.5 1.25)))
    ((loss 6) (dx (1.5 1)) (dgates (6 2 6 0)) (dexperts (5.25 5)))
    |}];
  let invalid =
    Iarray.mapi requests ~f:(fun replica (~indices, x) ->
      let indices = if replica = 0 then ids ~time:2 [: 3; 0; 1; 4 :] else indices in
      ~indices, x)
  in
  require_does_raise (fun () -> dispatch invalid);
  [%expect {| (Invalid_argument "Fox: index out of bounds") |}];
  soft_router ~client ~axis;
  [%expect
    {|
    ("Dense top-k" (loss true))
    ((replica 0)
     (input   true)
     (logits  true)
     (experts true))
    ((replica 1)
     (input   true)
     (logits  true)
     (experts true))
    |}];
  Openxla.Client.shutdown client
;;

let%expect_test "capacity is per source and expert groups are independent" =
  let client = Openxla.Client.cpus ~count:4 in
  let mesh = Mesh.create ~axes:[: "data", 2; "expert", 2 :] ~devices:[: 2; 0; 3; 1 :] in
  let axis = Mesh.axis mesh ~name:"expert" in
  let plan = E.create ~axis ~experts:4 ~capacity:1 in
  let inputs =
    Iarray.init 4 ~f:(fun replica ->
      let data = Mesh.Axis.rank (Mesh.axis mesh ~name:"data") ~replica in
      let scale = if data = 0 then 1. else -2. in
      rank_inputs ~rank:(Mesh.Axis.rank axis ~replica) ~scale)
  in
  Fox.pmap ~client ~result:`Host (differentiate plan) inputs
  |> Iarray.iter ~f:show_gradients;
  [%expect
    {|
    ((loss 15.75) (dx (1.75 1)) (dgates (20 5 14 0)) (dexperts (0.5 1.25)))
    ((loss -31.5) (dx (1.75 1)) (dgates (-40 -10 -28 0)) (dexperts (-1 -2.5)))
    ((loss 6) (dx (1.5 1)) (dgates (6 2 6 0)) (dexperts (5.25 5)))
    ((loss -12) (dx (1.5 1)) (dgates (-12 -4 -12 0)) (dexperts (-10.5 -10)))
    |}];
  Openxla.Client.shutdown client
;;
