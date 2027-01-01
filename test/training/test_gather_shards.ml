open! Core
open! Ox
open! Fox_core

let client = Openxla.Client.cpus ~count:4
let mesh = Mesh.create ~axes:[: "row", 2; "column", 2 :] ~devices:[: 2; 3; 0; 1 :]

let matrix =
  Tensor.init Float ~dims:[: 3; 3 :] ~f:(fun i ->
    Float.of_int ((3 * i.:(0)) + i.:(1) + 1))
;;

let layout =
  Sharding.create
    ~padding:`Zero
    mesh
    ~global:(Tensor.shape matrix)
    ~axes:[: Some "row"; Some "column" :]
;;

let shards =
  Iarray.init 4 ~f:(fun replica ->
    Sharding.partition layout ~replica matrix |> Value.of_tensor)
;;

let%fox loss ~(replay_in_remat : (bool[@static])) (shard : (Value.t[@shape [ 2; 2 ]]))
  : (Value.t[@shape []])
  =
  let weight = (Fox_nn.gather_shards ~layout ~replay_in_remat () [@fox]) shard in
  let total = Fox.Parallel.Group.psum ~axis:(Mesh.axis mesh ~name:"row") weight in
  Value.sum (Value.mul weight total)
;;

let gradient ~replay_in_remat = Fox.grad_and_value (Fox.remat (loss ~replay_in_remat))

let%expect_test "replay gathers both dimensions in tensor order and retains other \
                 collectives"
  =
  let trace replay_in_remat =
    let expr =
      Fox_effect.Private.with_axis_size ~replicas:4 ~f:(fun () ->
        Fox.Fn.trace
          (gradient ~replay_in_remat)
          ~in_tree_def:(Value_tree.Def.leaf_of_shape (Sharding.local_shape layout)))
    in
    List.iter expr.equations ~f:(fun { var; op } ->
      match op with
      | Grouped { operation; axis; value = _ } ->
        let pass = if Map.mem expr.replay_blocks var then "backward" else "forward" in
        let axis = Mesh.Axis.name axis in
        print_s [%message (pass : string) (axis : string) (operation : Op.Collective.t)]
      | _ -> ())
  in
  trace false;
  [%expect
    {|
    ((pass forward) (axis row) (operation (All_gather (replay_in_remat false))))
    ((pass forward) (axis column)
     (operation (All_gather (replay_in_remat false))))
    ((pass forward) (axis row) (operation Sum))
    ((pass backward) (axis row) (operation Sum))
    ((pass backward) (axis column) (operation Sum_scatter))
    ((pass backward) (axis row) (operation Sum_scatter))
    |}];
  trace true;
  [%expect
    {|
    ((pass forward) (axis row) (operation (All_gather (replay_in_remat true))))
    ((pass forward) (axis column)
     (operation (All_gather (replay_in_remat true))))
    ((pass forward) (axis row) (operation Sum))
    ((pass backward) (axis row) (operation (All_gather (replay_in_remat true))))
    ((pass backward) (axis column)
     (operation (All_gather (replay_in_remat true))))
    ((pass backward) (axis row) (operation Sum))
    ((pass backward) (axis column) (operation Sum_scatter))
    ((pass backward) (axis row) (operation Sum_scatter))
    |}]
;;

let%expect_test "padding is removed after gathering and its gradient is zero" =
  let gather = Fox_nn.gather_shards ~layout () in
  let outputs = Fox.pmap ~client ~result:`Host gather shards in
  print_s [%sexp (outputs.:(0) : Value.t)];
  [%expect {| (Tensor ((1 2 3) (4 5 6) (7 8 9)) (dims (3 3)) (type_ Float)) |}];
  let compare replay_in_remat =
    Fox.pmap ~client ~result:`Host (gradient ~replay_in_remat) shards
    |> Iarray.iter ~f:(fun (~value, ~gradient) ->
      print_s [%message (value : Value.t) (gradient : Value.t)])
  in
  compare false;
  [%expect
    {|
    ((value (Tensor 570 Float))
     (gradient (Tensor ((112 128) (0 0)) (dims (2 2)) (type_ Float))))
    ((value (Tensor 570 Float))
     (gradient (Tensor ((144 0) (0 0)) (dims (2 2)) (type_ Float))))
    ((value (Tensor 570 Float))
     (gradient (Tensor ((16 32) (64 80)) (dims (2 2)) (type_ Float))))
    ((value (Tensor 570 Float))
     (gradient (Tensor ((48 0) (96 0)) (dims (2 2)) (type_ Float))))
    |}];
  compare true;
  [%expect
    {|
    ((value (Tensor 570 Float))
     (gradient (Tensor ((112 128) (0 0)) (dims (2 2)) (type_ Float))))
    ((value (Tensor 570 Float))
     (gradient (Tensor ((144 0) (0 0)) (dims (2 2)) (type_ Float))))
    ((value (Tensor 570 Float))
     (gradient (Tensor ((16 32) (64 80)) (dims (2 2)) (type_ Float))))
    ((value (Tensor 570 Float))
     (gradient (Tensor ((48 0) (96 0)) (dims (2 2)) (type_ Float))))
    |}]
;;
