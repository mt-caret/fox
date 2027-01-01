open! Core
open! Ox
open! Fox_core

let spec (shape : Shape.t) =
  Fox.Spec.tensor (Iarray.to_list shape.dims |> List.map ~f:Fox.Dim.const)
;;

let global_spec layout = spec (Sharding.global layout)
let local_spec layout = spec (Sharding.local_shape layout)

let check layout cached =
  if Mesh.replicas (Sharding.mesh layout) <> Fox.Parallel.axis_size ()
  then invalid_arg "Mirrored_shards: mesh and replica count differ";
  if not (Shape.equal (Sharding.global layout) (Value.shape cached))
  then invalid_arg "Mirrored_shards: unexpected replica shape or type"
;;

let%fox local
  ~(layout : (Sharding.t[@static]))
  (cached : (Value.t[@fox.spec global_spec layout]))
  : (Value.t[@fox.spec local_spec layout])
  =
  check layout cached;
  let dims = Value.dims cached in
  let padded = (Sharding.padded layout).dims in
  let x =
    if Iarray.equal Int.equal dims padded
    then cached
    else
      Value.pad
        cached
        ~padding:(Iarray.mapi padded ~f:(fun i n -> ~before:0, ~after:(n - dims.:(i))))
  in
  Iarray.foldi (Sharding.axes layout) ~init:x ~f:(fun dim x -> function
    | None -> x
    | Some axis ->
      let dims = Value.dims x in
      let local = (Sharding.local_shape layout).dims.:(dim) in
      (* Expose [rank; local] in place of this padded dimension. *)
      let dims =
        Iarray.append
          (Iarray.subo dims ~len:dim)
          (Iarray.append
             [: Mesh.Axis.size axis; local :]
             (Iarray.subo dims ~pos:(dim + 1)))
      in
      Value.gather
        (Value.reshape x ~dims)
        ~dim
        ~indices:(Fox.Parallel.Group.axis_index ~axis ()))
;;

let%fox read
  ~(layout : (Sharding.t[@static]))
  ~(cached : (Value.t[@fox.spec global_spec layout]))
  ~(shard : (Value.t[@fox.spec local_spec layout]))
  : (Value.t[@fox.spec global_spec layout])
  =
  let%fox primal
    ~(cached : (Value.t[@fox.spec global_spec layout]))
    ~(shard : (Value.t[@fox.spec local_spec layout]))
    : (Value.t[@fox.spec global_spec layout])
    =
    check layout cached;
    if not (Shape.equal (Sharding.local_shape layout) (Value.shape shard))
    then invalid_arg "Mirrored_shards: unexpected shard shape or type";
    cached
  in
  let%fox tangent
    ~(input :
        cached:(Value.t[@fox.spec global_spec layout])
        * shard:(Value.t[@fox.spec local_spec layout]))
    ~(primal : (Value.t[@fox.spec global_spec layout]))
    ~(tangent :
        cached:(Value.t[@fox.spec global_spec layout])
        * shard:(Value.t[@fox.spec local_spec layout]))
    : (Value.t[@fox.spec global_spec layout])
    =
    let _ = input, primal in
    let ~cached:_, ~shard = tangent in
    (Fox_nn.gather_shards ~layout () [@fox]) shard
  in
  (Fox.custom_jvp primal ~tangent [@fox]) ~cached ~shard
;;

let%expect_test "a cached read transposes into the owner's padded tile" =
  let client = Openxla.Client.cpus ~count:4 in
  let mesh = Mesh.create ~axes:[: "row", 2; "col", 2 :] ~devices:[: 2; 0; 3; 1 :] in
  let cached =
    Tensor.init Float ~dims:[: 3; 3 :] ~f:(fun i ->
      Float.of_int ((3 * i.:(0)) + i.:(1) + 1))
    |> Value.of_tensor
  in
  let layout =
    Sharding.create
      ~padding:`Zero
      mesh
      ~global:(Value.shape cached)
      ~axes:[: Some "row"; Some "col" :]
  in
  let scale x by = Tensor.scale (Value.to_tensor_exn x) by |> Value.of_tensor in
  let on_replicas f inputs = Fox.pmap ~client ~result:`Host f inputs in
  let shards = on_replicas (local ~layout) (Iarray.init 4 ~f:(fun _ -> cached)) in
  print_s [%sexp (shards : Value.t iarray)];
  [%expect
    {|
    ((Tensor ((3 0) (6 0)) (dims (2 2)) (type_ Float))
     (Tensor ((9 0) (0 0)) (dims (2 2)) (type_ Float))
     (Tensor ((1 2) (4 5)) (dims (2 2)) (type_ Float))
     (Tensor ((7 8) (0 0)) (dims (2 2)) (type_ Float)))
    |}];
  let pullbacks =
    Iarray.mapi shards ~f:(fun rank shard ->
      (~cached, ~shard), scale cached (Float.of_int (rank + 1)))
    |> on_replicas (Fox.vjp (read ~layout))
  in
  let cache_gradients =
    Iarray.map pullbacks ~f:(fun (~value:_, ~cotangent:(~cached, ~shard:_)) ->
      Value.to_tensor_exn cached |> Tensor.sum |> Value.of_tensor)
  in
  let shard_gradients =
    Iarray.map pullbacks ~f:(fun (~value:_, ~cotangent:(~cached:_, ~shard)) -> shard)
  in
  print_s [%message (cache_gradients : Value.t iarray) (shard_gradients : Value.t iarray)];
  [%expect
    {|
    ((cache_gradients
      ((Tensor 0 Float) (Tensor 0 Float) (Tensor 0 Float) (Tensor 0 Float)))
     (shard_gradients
      ((Tensor ((30 0) (60 0)) (dims (2 2)) (type_ Float))
       (Tensor ((90 0) (0 0)) (dims (2 2)) (type_ Float))
       (Tensor ((10 20) (40 50)) (dims (2 2)) (type_ Float))
       (Tensor ((70 80) (0 0)) (dims (2 2)) (type_ Float)))))
    |}];
  let derivative =
    Iarray.map shards ~f:(fun shard ->
      (~cached, ~shard), (~cached:(scale cached 2.), ~shard:(scale shard 2.)))
    |> on_replicas (Fox.jvp (read ~layout))
  in
  let ~value, ~tangent = derivative.:(0) in
  print_s [%message (value : Value.t) (tangent : Value.t)];
  [%expect
    {|
    ((value (Tensor ((1 2 3) (4 5 6) (7 8 9)) (dims (3 3)) (type_ Float)))
     (tangent (Tensor ((2 4 6) (8 10 12) (14 16 18)) (dims (3 3)) (type_ Float))))
    |}]
;;
