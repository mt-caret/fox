open! Core
open! Ox
open! Fox_core
module Layout = Sharding.Tree

(* Differentiate the input as well as both projections. Its replicated copies see
   different contributions in the backward pass. *)
module Inputs = struct
  type t =
    { x : Value.t [@shape [ batch; 2 ]]
    ; up : Value.t [@shape [ 2; hidden ]]
    ; up_bias : Value.t [@shape [ hidden ]]
    ; down : Value.t [@shape [ hidden; 2 ]]
    ; down_bias : Value.t [@shape [ 2 ]]
    }
  [@@deriving fox, sexp_of]
end

module Optim = Fox_optim.Make (Inputs)

let inputs : Inputs.t =
  let matrix rows = Tensor.of_list2_exn Float rows |> Value.of_tensor in
  let vector xs = Tensor.of_list Float xs |> Value.of_tensor in
  { x = matrix [ [ 1.; 0. ]; [ 0.; -2. ]; [ 2.; 1. ]; [ 1.; 1. ] ]
  ; up = matrix [ [ 2.; 1.; -1.; 1. ]; [ 1.; -1.; 2.; 1. ] ]
  ; up_bias = vector [ 1.; 2.; 0.5; 1. ]
  ; down = matrix [ [ 2.; 1. ]; [ -1.; 1. ]; [ 1.; -1. ]; [ 0.; 2. ] ]
  ; down_bias = vector [ 1.; -1. ]
  }
;;

let%fox loss
  ~(axis : (Mesh.Axis.t option[@static]))
  ({ x; up; up_bias; down; down_bias } : Inputs.t)
  : (Value.t[@shape []])
  =
  let linear = Fox_nn.linear () [@fox] in
  let h = linear ~weight:up ~bias:up_bias x |> (Fox_nn.relu [@fox]) in
  let project =
    match axis with
    | None -> linear
    | Some axis -> Fox_nn.row_parallel_linear ~axis () [@fox]
  in
  let y = project ~weight:down ~bias:down_bias h in
  Value.mean (Value.mul y y)
;;

let%fox step
  ~(mesh : (Mesh.t[@static]))
  ~(layout : (Layout.t[@static]))
  (inputs : Inputs.t)
  : value:(Value.t[@shape []]) * gradient:Inputs.t
  =
  let axis = Mesh.axis mesh ~name:"model" in
  let ~value, ~gradient = (Fox.grad_and_value (loss ~axis:(Some axis)) [@fox]) inputs in
  let gradient = (Optim.average_sharded_gradients ~layout [@fox]) gradient in
  ~value:(Fox.Parallel.Group.pmean ~axis:(Mesh.axis mesh ~name:"data") value), ~gradient
;;

let leaf mesh ~dims ~axes =
  Sharding.create mesh ~global:{ dims; type_ = T Float } ~axes |> Layout.leaf
;;

let layout mesh =
  let model = Some "model" in
  Layout.node
    [ "x", leaf mesh ~dims:[: 4; 2 :] ~axes:[: Some "data"; None :]
    ; "up", leaf mesh ~dims:[: 2; 4 :] ~axes:[: None; model :]
    ; "up_bias", leaf mesh ~dims:[: 4 :] ~axes:[: model :]
    ; "down", leaf mesh ~dims:[: 4; 2 :] ~axes:[: model; None :]
    ; "down_bias", leaf mesh ~dims:[: 2 :] ~axes:[: None :]
    ]
;;

let reference () =
  eval ~f:(fun () -> (Fox.grad_and_value (loss ~axis:None) [@fox]) inputs)
;;

let run ~client ~mesh =
  let input = layout mesh in
  let output = Layout.pair ~fst:(leaf mesh ~dims:[::] ~axes:[::]) ~snd:input in
  let run =
    Fox.shard_map ~client ~mesh ~input ~output ~result:`Host (step ~mesh ~layout:input)
  in
  let partition inputs ~replica =
    Inputs.tree_of_t inputs |> Layout.partition input ~replica |> Inputs.t_of_tree
  in
  let ~value:loss, ~gradient:full = reference () in
  let local =
    Iarray.init (Mesh.replicas mesh) ~f:(fun replica -> partition inputs ~replica)
  in
  let gradients x = Inputs.tree_of_t x |> Value_tree.flatten in
  let results = run local in
  Iarray.iteri results ~f:(fun replica (~value, ~gradient) ->
    let expected = partition full ~replica in
    List.iter2_exn
      (loss :: gradients expected)
      (value :: gradients gradient)
      ~f:(fun expected actual ->
        if not
             (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual))
        then
          raise_s
            [%message
              "Tensor-parallel result differs"
                (replica : int)
                (expected : Value.t)
                (actual : Value.t)]));
  Iarray.map results ~f:(fun (~value, ~gradient:_) -> Value.to_float_exn value)
;;

let four ~data ~model =
  Mesh.create ~axes:[: "data", data; "model", model :] ~devices:[: 2; 0; 3; 1 :]
;;

let%expect_test "column and row projections reproduce the dense loss and every gradient" =
  let ~value, ~gradient = reference () in
  print_s [%message (value : Value.t) (gradient : Inputs.t)];
  [%expect
    {|
    ((value (Tensor 78.5 Float))
     (gradient
      ((x
        (Tensor ((14.25 7.5) (1.5 -1.5) (28.5 13.125) (18.5 10.625)) (dims (4 2))
         (type_ Float)))
       (up
        (Tensor ((29.125 4 -2.75 24.75) (15.75 -1.5 -1.5 12.5)) (dims (2 4))
         (type_ Float)))
       (up_bias (Tensor (20 4.25 -1.5 17) (dims (4)) (type_ Float)))
       (down
        (Tensor ((27.25 39.5) (12.125 26.125) (4.5 5.5) (18.875 27.125))
         (dims (4 2)) (type_ Float)))
       (down_bias (Tensor (5 9.25) (dims (2)) (type_ Float))))))
    |}];
  let client = Openxla.Client.cpus ~count:4 in
  let show ~data ~model =
    let losses = run ~client ~mesh:(four ~data ~model) in
    print_s [%message (data : int) (model : int) (losses : float iarray)]
  in
  show ~data:1 ~model:4;
  [%expect {| ((data 1) (model 4) (losses (78.5 78.5 78.5 78.5))) |}];
  show ~data:4 ~model:1;
  [%expect {| ((data 4) (model 1) (losses (78.5 78.5 78.5 78.5))) |}];
  show ~data:2 ~model:2;
  [%expect {| ((data 2) (model 2) (losses (78.5 78.5 78.5 78.5))) |}];
  Openxla.Client.shutdown client
;;

let%expect_test "hidden activations stay local between the two products" =
  let show ~data ~model =
    let mesh = four ~data ~model in
    let layout = layout mesh in
    let expr =
      Fox_effect.Private.with_axis_size ~replicas:4 ~f:(fun () ->
        Fox.Fn.trace (step ~mesh ~layout) ~in_tree_def:(Layout.local_def layout))
    in
    List.filter_map expr.equations ~f:(fun { var; op } ->
      match op with
      | Grouped { operation; axis; value = _ } when Mesh.Axis.size axis > 1 ->
        let name = Mesh.Axis.name axis in
        let dims = Expr.Var.dims var in
        Some [%sexp (name : string), (operation : Op.Collective.t), (dims : int iarray)]
      | _ -> None)
    |> fun ops -> Sexp.List ops |> print_s
  in
  show ~data:1 ~model:4;
  [%expect {| ((model Sum (4 2)) (model Sum (4 2)) (model Sum (2)) (model Sum (4 2))) |}];
  show ~data:4 ~model:1;
  [%expect
    {|
    ((data Sum (4 2)) (data Sum (2)) (data Sum (2 4)) (data Sum (4))
     (data Mean ()))
    |}];
  show ~data:2 ~model:2;
  [%expect
    {|
    ((model Sum (2 2)) (model Sum (2 2)) (data Sum (2 2)) (data Sum (2))
     (model Sum (2)) (data Sum (2 2)) (data Sum (2)) (model Sum (2 2))
     (data Mean ()))
    |}]
;;

let%test_unit "two GPUs match the dense reference with either axis split" =
  if [%equal: string option] (Sys.getenv "FOX_TEST_MULTI_GPU") (Some "1")
  then (
    let client = Openxla.Client.gpus ~devices:[: 0; 1 :] ~memory_fraction:0.2 () in
    Exn.protect
      ~finally:(fun () -> Openxla.Client.shutdown client)
      ~f:(fun () ->
        List.iter [ 1; 2 ] ~f:(fun model ->
          let mesh =
            Mesh.create ~axes:[: "data", 2 / model; "model", model :] ~devices:[: 1; 0 :]
          in
          ignore (run ~client ~mesh : float iarray))))
;;

let%expect_test "a bias-free Bfloat16 batch reduces in Float32" =
  let mesh = Mesh.create ~axes:[: "model", 2 :] ~devices:[: 1; 0 :] in
  let axis = Mesh.axis mesh ~name:"model" in
  let values ~dims xs =
    Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float)
    |> Tensor.reshape ~dims
    |> Value.of_tensor
  in
  let weight = values ~dims:[: 2; 1 :] [ 1.; 1. ] in
  let rows = values ~dims:[: 1; 2; 2 :] in
  (* Each local product is exactly representable. The last sum, 1 + 256, rounds to 256
     only when the projection returns Bfloat16. *)
  let inputs = [: rows [ 4.; 3.; 1.; 0. ]; rows [ -8.; 0.; 256.; 0. ] :] in
  let client = Openxla.Client.cpus ~count:2 in
  let show ?out_type () =
    let%fox project (x : (Value.t[@shape [ batch; rows; 2 ]]))
      : (Value.t[@shape [ batch; rows; 1 ]])
      =
      (Fox_nn.row_parallel_linear ~axis ?out_type () [@fox]) ~weight x
    in
    let expr =
      Fox_effect.Private.with_axis_size ~replicas:2 ~f:(fun () ->
        Fox.Fn.trace
          project
          ~in_tree_def:(Value_tree.Def.leaf_of_shape (Value.shape inputs.:(0))))
    in
    let types =
      List.filter_map expr.equations ~f:(fun { var; op } ->
        match op with
        | Matmul { lhs = _; rhs = _; out_type = _; precision = _ } ->
          Some ("product", (Expr.Var.shape var).type_)
        | Grouped { axis = _; operation = Sum; value = _ } ->
          Some ("sum", (Expr.Var.shape var).type_)
        | _ -> None)
    in
    let outputs = Fox.pmap ~client ~result:`Host project inputs in
    print_s [%message (types : (string * Type.Packed.t) list) (outputs : Value.t iarray)]
  in
  show ();
  [%expect
    {|
    ((types ((product Bfloat16) (sum Float32)))
     (outputs
      ((Tensor (((-1) (256))) (dims (1 2 1)) (type_ Bfloat16))
       (Tensor (((-1) (256))) (dims (1 2 1)) (type_ Bfloat16)))))
    |}];
  show ~out_type:(T Float32) ();
  [%expect
    {|
    ((types ((product Float32) (sum Float32)))
     (outputs
      ((Tensor (((-1) (257))) (dims (1 2 1)) (type_ Float32))
       (Tensor (((-1) (257))) (dims (1 2 1)) (type_ Float32)))))
    |}];
  Openxla.Client.shutdown client
;;
