open! Core
open! Ox
open! Expect_test_helpers_core
open! Fox_core

module Gradients = struct
  type t =
    { row : Value.t [@shape [ 1; n ]]
    ; bias : Value.t [@shape []]
    }
  [@@deriving fox]
end

module Optim = Fox_optim.Make (Gradients)
module Layout = Sharding.Tree

let client = Openxla.Client.cpus ~count:4
let mesh = Mesh.create ~axes:[: "data", 2; "model", 2 :] ~devices:[: 2; 3; 0; 1 :]
let model = Mesh.axis mesh ~name:"model"

let tensor ~dims ~axes =
  Sharding.create ~padding:`Zero mesh ~global:{ Shape.dims; type_ = T Float } ~axes
  |> Layout.leaf
;;

let row_layout =
  Sharding.create
    ~padding:`Zero
    mesh
    ~global:{ Shape.dims = [: 1; 3 :]; type_ = T Float }
    ~axes:[: None; Some "model" :]
;;

let layout =
  Layout.node [ "row", Layout.leaf row_layout; "bias", tensor ~dims:[::] ~axes:[::] ]
;;

let clip =
  Fox.shard_map
    ~client
    ~mesh
    ~input:layout
    ~output:layout
    ~result:`Host
    (Optim.clip_shards_by_global_norm ~layout ~max_norm:6.5)
;;

let shards ~first ~last ~bias =
  Iarray.init (Mesh.replicas mesh) ~f:(fun replica ->
    let row =
      match Mesh.Axis.rank model ~replica with
      | 0 -> [ first; 0. ]
      | _ -> [ last; Float.nan ]
    in
    { Gradients.row = Value.of_tensor (Tensor.of_list2_exn Float [ row ])
    ; bias = Value.of_float bias
    })
;;

let show gradients =
  Iarray.iter gradients ~f:(fun { Gradients.row; bias } ->
    print_s [%message (row : Value.t) (bias : Value.t)])
;;

let%expect_test "the global gradient is [3; 0; 4; 12], ignoring replicas and padding" =
  show (clip (shards ~first:3. ~last:4. ~bias:12.));
  [%expect
    {|
    ((row (Tensor ((1.5 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 6 Float)))
    ((row (Tensor ((2 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 6 Float)))
    ((row (Tensor ((1.5 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 6 Float)))
    ((row (Tensor ((2 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 6 Float)))
    |}];
  show (clip (shards ~first:1. ~last:2. ~bias:3.));
  [%expect
    {|
    ((row (Tensor ((1 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 3 Float)))
    ((row (Tensor ((2 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 3 Float)))
    ((row (Tensor ((1 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 3 Float)))
    ((row (Tensor ((2 0)) (dims (1 2)) (type_ Float))) (bias (Tensor 3 Float)))
    |}]
;;

let%expect_test "a nonfinite logical element reaches every shard but padding stays zero" =
  let classify x = if Float.is_nan x then "NaN" else Float.to_string x in
  clip (shards ~first:1. ~last:Float.infinity ~bias:3.)
  |> Iarray.iter ~f:(fun { Gradients.row; bias } ->
    let values = Value.to_typed_tensor_exn Float row in
    let row = List.init 2 ~f:(fun i -> classify (Tensor.Typed.get values [: 0; i :])) in
    let bias = classify (Value.to_float_exn bias) in
    print_s [%message (row : string list) (bias : string)]);
  [%expect
    {|
    ((row (NaN NaN)) (bias NaN))
    ((row (NaN 0.)) (bias NaN))
    ((row (NaN NaN)) (bias NaN))
    ((row (NaN 0.)) (bias NaN))
    |}]
;;

let%expect_test "an empty Float32 shard does not change the norm of large gradients" =
  let module Single = Fox_optim.Make (Value) in
  let layout =
    Sharding.create
      ~padding:`Zero
      mesh
      ~global:{ Shape.dims = [: 1; 3 :]; type_ = T Float32 }
      ~axes:[: Some "data"; Some "model" :]
    |> Layout.leaf
  in
  let clip =
    Fox.shard_map
      ~client
      ~mesh
      ~input:layout
      ~output:layout
      ~result:`Host
      (Single.clip_shards_by_global_norm ~layout ~max_norm:1.)
  in
  let row x = Tensor.of_list2_exn Float32 [ x ] |> Value.of_tensor in
  let padding = row [ Float32.nan; Float32.nan ] in
  clip [: padding; padding; row [ 3e30s; 0.s ]; row [ 4e30s; Float32.nan ] :]
  |> Iarray.iter ~f:(fun vector ->
    Value.to_typed_tensor_exn Float32 vector
    |> Tensor.Typed.map Float ~f:(fun x ->
      Float.round_decimal (Float32.to_float x) ~decimal_digits:5)
    |> Value.of_typed_tensor
    |> [%sexp_of: Value.t]
    |> print_s);
  [%expect
    {|
    (Tensor ((0 0)) (dims (1 2)) (type_ Float))
    (Tensor ((0 0)) (dims (1 2)) (type_ Float))
    (Tensor ((0.6 0)) (dims (1 2)) (type_ Float))
    (Tensor ((0.8 0)) (dims (1 2)) (type_ Float))
    |}]
;;

let%expect_test "the gather adjoint already summed the split axis, the bias needs both" =
  let%fox step ~(parameters : Gradients.t) ~(target : (Value.t[@shape []])) : Gradients.t =
    let%fox loss (params : Gradients.t) : (Value.t[@shape []]) =
      let whole =
        (Fox_nn.gather_shards ~layout:row_layout ~replay_in_remat:true () [@fox])
          params.row
      in
      let error = Value.sub whole (Value.broadcast target ~dims:(Value.dims whole)) in
      let offset = Value.sub params.bias target in
      Value.add (Value.sum (Value.mul error error)) (Value.mul offset offset)
    in
    (Fox.grad (Fox.remat loss) [@fox]) parameters
    |> (Optim.average_sharded_gradients ~layout [@fox])
  in
  let inputs =
    Iarray.mapi (shards ~first:1. ~last:3. ~bias:0.) ~f:(fun replica parameters ->
      ~parameters, ~target:(Value.of_float (Float.of_int (replica + 1))))
  in
  show (Fox.pmap ~client ~result:`Host step inputs);
  [%expect
    {|
    ((row (Tensor ((-3 -5)) (dims (1 2)) (type_ Float))) (bias (Tensor -5 Float)))
    ((row (Tensor ((1 0)) (dims (1 2)) (type_ Float))) (bias (Tensor -5 Float)))
    ((row (Tensor ((-3 -5)) (dims (1 2)) (type_ Float))) (bias (Tensor -5 Float)))
    ((row (Tensor ((1 0)) (dims (1 2)) (type_ Float))) (bias (Tensor -5 Float)))
    |}]
;;
