open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let devices = [: 2; 3; 0; 1 :]
let mesh = Fox.Mesh.create ~axes:[: "data", 2; "model", 2 :] ~devices

let%expect_test "each named axis keeps the other coordinates fixed" =
  let groups name = Mesh.axis mesh ~name |> Mesh.Axis.groups in
  let data = groups "data" in
  let model = groups "model" in
  print_s [%message (data : int iarray iarray) (model : int iarray iarray)];
  [%expect {|
    ((data  ((2 0) (3 1)))
     (model ((2 3) (0 1))))
    |}];
  for replica = 0 to Mesh.replicas mesh - 1 do
    let coordinates = Mesh.coordinates mesh ~replica in
    let round_trip = Mesh.replica mesh ~coordinates in
    print_s [%message (replica : int) (coordinates : int iarray) (round_trip : int)]
  done;
  [%expect
    {|
    ((replica 0) (coordinates (1 0)) (round_trip 0))
    ((replica 1) (coordinates (1 1)) (round_trip 1))
    ((replica 2) (coordinates (0 0)) (round_trip 2))
    ((replica 3) (coordinates (0 1)) (round_trip 3))
    |}]
;;

let%expect_test "a three-dimensional mesh enumerates axis groups in row-major order" =
  let mesh =
    Mesh.create
      ~axes:[: "x", 2; "y", 3; "z", 2 :]
      ~devices:(Iarray.init 12 ~f:(fun i -> 5 * i % 12))
  in
  Iarray.iter (Mesh.axes mesh) ~f:(fun axis ->
    let name = Mesh.Axis.name axis in
    let groups = Mesh.Axis.groups axis in
    print_s [%message (name : string) (groups : int iarray iarray)]);
  [%expect
    {|
    ((name x)
     (groups (
       (0  6)
       (5  11)
       (10 4)
       (3  9)
       (8  2)
       (1  7))))
    ((name y)
     (groups (
       (0  10 8)
       (5  3  1)
       (6  4  2)
       (11 9  7))))
    ((name z)
     (groups (
       (0  5)
       (10 3)
       (8  1)
       (6  11)
       (4  9)
       (2  7))))
    |}]
;;

let%expect_test "a pair of sharded dimensions with explicit padding" =
  let x =
    Tensor.init Int64 ~dims:[: 2; 3 :] ~f:(fun ij ->
      Int64.of_int ((ij.:(0) * 3) + ij.:(1) + 1))
  in
  let global = Tensor.shape x in
  let axes = [: Some "model"; Some "data" :] in
  require_does_raise (fun () -> Fox.Sharding.create mesh ~global ~axes);
  [%expect
    {|
    ("Sharding: dimension is not divisible by axis size"
     (dim    1)
     (extent 3)
     (size   2))
    |}];
  let spec = Sharding.create mesh ~padding:`Zero ~global ~axes in
  let local_shape = Sharding.local_shape spec in
  let padded = Sharding.padded spec in
  print_s [%message (global : Shape.t) (local_shape : Shape.t) (padded : Shape.t)];
  [%expect
    {|
    ((global ((dims (2 3)) (type_ Int64)))
     (local_shape ((dims (1 2)) (type_ Int64)))
     (padded ((dims (2 4)) (type_ Int64))))
    |}];
  for replica = 0 to Mesh.replicas mesh - 1 do
    let slice = Sharding.slice spec ~replica in
    let part = Sharding.partition spec ~replica x in
    print_s [%message (replica : int) (slice : Sharding.slice) (part : Tensor.t)]
  done;
  [%expect
    {|
    ((replica 0)
     (slice (
       (offsets (0 2))
       (lengths (1 1))))
     (part ((3 0))))
    ((replica 1)
     (slice (
       (offsets (1 2))
       (lengths (1 1))))
     (part ((6 0))))
    ((replica 2)
     (slice (
       (offsets (0 0))
       (lengths (1 2))))
     (part ((1 2))))
    ((replica 3)
     (slice (
       (offsets (1 0))
       (lengths (1 2))))
     (part ((4 5))))
    |}]
;;

let%expect_test "only the first copy of a shard owns its logical slice" =
  let x = Tensor.indices [: 7 :] in
  let spec =
    Sharding.create mesh ~padding:`Zero ~global:(Tensor.shape x) ~axes:[: Some "data" :]
  in
  for replica = 0 to Mesh.replicas mesh - 1 do
    let primary = Sharding.is_primary spec ~replica in
    let slice = Sharding.slice spec ~replica in
    let part = Sharding.partition spec ~replica x in
    print_s
      [%message
        (replica : int) (primary : bool) (slice : Sharding.slice) (part : Tensor.t)]
  done;
  [%expect
    {|
    ((replica 0)
     (primary true)
     (slice (
       (offsets (1))
       (lengths (0))))
     (part (0)))
    ((replica 1)
     (primary false)
     (slice (
       (offsets (1))
       (lengths (0))))
     (part (0)))
    ((replica 2)
     (primary true)
     (slice (
       (offsets (0))
       (lengths (1))))
     (part (7)))
    ((replica 3)
     (primary false)
     (slice (
       (offsets (0))
       (lengths (1))))
     (part (7)))
    |}];
  let scalar = Tensor.of_lit Bool true in
  let replicated = Sharding.create mesh ~global:(Tensor.shape scalar) ~axes:[::] in
  let primary =
    Iarray.filter devices ~f:(fun replica -> Sharding.is_primary replicated ~replica)
  in
  print_s [%message (primary : int iarray)];
  [%expect {| (primary (2)) |}]
;;

let%expect_test "reject invalid layouts before staging" =
  let axes = [: "x", 2; "y", 2 :] in
  require_does_raise (fun () -> Mesh.create ~axes ~devices:[: 0; 1; 1; 2 :]);
  [%expect {| ("Mesh: duplicate replica" (replica 1)) |}];
  require_does_raise (fun () -> Mesh.create ~axes ~devices:[: 0; 1; 2; 4 :]);
  [%expect
    {|
    ("Mesh: replica out of range"
      (replica  4)
      (replicas 4))
    |}];
  require_does_raise (fun () -> Mesh.create ~devices ~axes:[: "x", 2; "x", 2 :]);
  [%expect {| ("Mesh: duplicate axis" (name x)) |}];
  require_does_raise (fun () -> Mesh.create ~devices ~axes:[: "x", 0 :]);
  [%expect
    {|
    ("Mesh: invalid axis size"
      (name      x)
      (size      0)
      (remaining 4))
    |}];
  require_does_raise (fun () -> Mesh.create ~devices ~axes:[: "x", 2 :]);
  [%expect {| (Invalid_argument "Mesh: axis sizes do not cover the devices") |}];
  require_does_raise (fun () -> Mesh.replica mesh ~coordinates:[: 2; 0 :]);
  [%expect
    {|
    ("Mesh: coordinate out of range"
      (axis       data)
      (coordinate 2)
      (size       2))
    |}];
  let global = Shape.{ dims = [: 2; 2 :]; type_ = T Float32 } in
  require_does_raise (fun () -> Sharding.create mesh ~global ~axes:[: Some "data" :]);
  [%expect
    {|
    (Invalid_argument
     "Sharding: expected one axis specification per tensor dimension")
    |}];
  require_does_raise (fun () -> Sharding.create mesh ~global ~axes:[: Some "x"; None :]);
  [%expect {| ("Mesh: unknown axis" (name x)) |}];
  require_does_raise (fun () ->
    Sharding.create mesh ~global ~axes:[: Some "data"; Some "data" :]);
  [%expect {| ("Sharding: repeated axis" (name data)) |}];
  let global = Shape.{ dims = [: Int.max_value :]; type_ = T Bool } in
  require_does_raise (fun () ->
    Sharding.create ~padding:`Zero mesh ~global ~axes:[: Some "data" :]);
  [%expect {| (Invalid_argument "Sharding: padded extent overflows") |}]
;;
