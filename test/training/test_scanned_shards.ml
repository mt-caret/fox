open! Core
open! Ox
open! Expect_test_helpers_core
open! Fox_core
module Optim = Fox_optim.Make (Value)

let client = Openxla.Client.cpus ~count:4
let mesh = Mesh.create ~axes:[: "fsdp", 2; "data", 2 :] ~devices:[: 2; 3; 0; 1 :]

let layout ~dims ~axes =
  Sharding.create ~padding:`Zero mesh ~global:{ Shape.dims; type_ = T Float } ~axes
;;

let matrix = layout ~dims:[: 3; 3 :] ~axes:[: Some "fsdp"; None :]
let stack = layout ~dims:[: 2; 3; 3 :] ~axes:[: None; Some "fsdp"; None :]
let params = Sharding.Tree.leaf stack

(* Each layer receives one local shard. The final carry and the two auxiliary losses
   contribute independent cotangents to the reverse loop. *)
let%fox block
  ~(replay_in_remat : (bool[@static]))
  ~(carry : (Value.t[@shape [ 1; 3 ]]))
  ~(input : (Value.t[@shape [ 2; 3 ]]))
  : carry:(Value.t[@shape [ 1; 3 ]]) * output:(Value.t[@shape []])
  =
  let weight = (Fox_nn.gather_shards ~layout:matrix ~replay_in_remat () [@fox]) input in
  let carry = Value.matmul carry weight in
  ~carry, ~output:(Value.sum (Value.mul carry carry))
;;

let%fox gradient
  ~(replay_in_remat : (bool[@static]))
  (weights : (Value.t[@shape [ 2; 2; 3 ]]))
  : (Value.t[@shape [ 2; 2; 3 ]])
  =
  let rank =
    Value.add (Value.cast (Fox.Parallel.axis_index ()) Float) (Value.of_float 1.)
  in
  let row =
    Tensor.init Float ~dims:[: 1; 3 :] ~f:(fun i -> Float.of_int (i.:(1) + 1))
    |> Value.of_tensor
  in
  let init = Value.mul row (Value.broadcast rank ~dims:(Value.dims row)) in
  let%fox loss (shards : (Value.t[@shape [ 2; 2; 3 ]])) : (Value.t[@shape []]) =
    let ~carry, ~outputs =
      Fox.Control.scan (Fox.remat (block ~replay_in_remat)) ~init shards
    in
    Value.add (Value.sum carry) (Value.sum outputs)
  in
  (Fox.grad loss [@fox]) weights
  |> (Optim.average_sharded_gradients ~layout:params [@fox])
;;

let%expect_test "a replay barrier includes the shard, carry and both incoming cotangents" =
  let show ~replay_in_remat =
    let expr =
      Fox_effect.Private.with_axis_size ~replicas:4 ~f:(fun () ->
        Fox.Fn.trace
          (gradient ~replay_in_remat)
          ~in_tree_def:(Value_tree.Def.leaf_of_shape (Sharding.local_shape stack)))
    in
    List.iter expr.regions ~f:(fun r ->
      let ~reverse, ~body, ~inputs =
        match r.body with
        | Scan { reverse; body; steps = _; carry; items } ->
          ~reverse, ~body, ~inputs:(List.take body.parameters (carry + items))
        | Cond _ -> failwith "expected a scan"
      in
      let results = Nonempty_list.to_list r.results |> List.map ~f:Expr.Var.dims in
      let barriers =
        Expr.replay_inputs body
        |> Map.data
        |> List.map ~f:(fun vars ->
          List.filter inputs ~f:(Set.mem vars) |> List.map ~f:Expr.Var.dims)
      in
      let operations =
        List.filter_map body.equations ~f:(fun eq ->
          match eq.op with
          | Grouped { operation; axis = _; value = _ } -> Some operation
          | _ -> None)
      in
      print_s
        [%message
          (reverse : bool)
            (results : int iarray list)
            (barriers : int iarray list list)
            (operations : Op.Collective.t list)])
  in
  show ~replay_in_remat:false;
  [%expect
    {|
    ((reverse false)
     (results ((1 3) (2) (2 2 2 3) (2 1 3)))
     (barriers ())
     (operations ((All_gather (replay_in_remat false)))))
    ((reverse true)
     (results ((1 3) (2 2 3)))
     (barriers (((1 3) () (2 2 3) (1 3))))
     (operations (Sum_scatter)))
    |}];
  show ~replay_in_remat:true;
  [%expect
    {|
    ((reverse false)
     (results ((1 3) (2) (2 1 3)))
     (barriers ((
       (1 3)
       (2 3))))
     (operations ((All_gather (replay_in_remat true)))))
    ((reverse true)
     (results ((1 3) (2 2 3)))
     (barriers ((
       (1 3)
       ()
       (2 3)
       (1 3))))
     (operations ((All_gather (replay_in_remat true)) Sum_scatter)))
    |}]
;;

let%expect_test "two sharded layers match the analytic gradient and donate the stack" =
  let weights =
    Tensor.init Float ~dims:[: 2; 3; 3 :] ~f:(fun i ->
      if i.:(1) = i.:(2) then Float.of_int (i.:(0) + 1) else 0.)
  in
  (* W1 = I, W2 = 2I. On input x the two gradients are the outer products of x with 2 +
     10x and 1 + 4x. Average over x = rank * [1,2,3] for ranks 1 through 4. *)
  let expected =
    Tensor.init Float ~dims:[: 2; 3; 3 :] ~f:(fun i ->
      let x = Float.of_int (i.:(1) + 1)
      and y = Float.of_int (i.:(2) + 1) in
      x *. if i.:(0) = 0 then 5. +. (75. *. y) else 2.5 +. (30. *. y))
  in
  let run ~replay_in_remat =
    let inputs =
      Fox_jit.device_put_sharded (module Value) ~client (fun ~replica ->
        Sharding.partition stack ~replica weights |> Value.of_tensor)
    in
    let transfers = Fox_jit.Transfers.create () in
    let outputs =
      Fox.shard_map
        ~client
        ~mesh
        ~input:params
        ~output:params
        ~donate:(fun x -> [ x ])
        ~transfers
        (gradient ~replay_in_remat)
        inputs
    in
    let donations = Fox_jit.Transfers.donations transfers in
    let downloads = Fox_jit.Transfers.downloads transfers in
    print_s [%message (donations : int) (downloads : int)];
    Iarray.iteri outputs ~f:(fun replica result ->
      let actual = Value.to_tensor_exn result in
      Fox_jit.release result;
      let local = Sharding.partition stack ~replica expected in
      if not (Tensor.allclose actual local)
      then
        raise_s
          [%message
            "Wrong gradient" (replica : int) (actual : Tensor.t) (local : Tensor.t)];
      if replica % 2 = 0 then print_s [%message (replica : int) (actual : Tensor.t)]);
    require_does_raise (fun () -> Fox_jit.block_until_ready inputs.:(0))
  in
  run ~replay_in_remat:false;
  [%expect
    {|
    ((donations 4)
     (downloads 0))
    ((replica 0)
     (actual (
       ((240  465   690)   (0 0 0))
       ((97.5 187.5 277.5) (0 0 0)))))
    ((replica 2)
     (actual (
       ((80   155  230)  (160 310 460))
       ((32.5 62.5 92.5) (65  125 185)))))
    (Invalid_argument "Fox: device value has been donated")
    |}];
  run ~replay_in_remat:true;
  [%expect
    {|
    ((donations 4)
     (downloads 0))
    ((replica 0)
     (actual (
       ((240  465   690)   (0 0 0))
       ((97.5 187.5 277.5) (0 0 0)))))
    ((replica 2)
     (actual (
       ((80   155  230)  (160 310 460))
       ((32.5 62.5 92.5) (65  125 185)))))
    (Invalid_argument "Fox: device value has been donated")
    |}]
;;
