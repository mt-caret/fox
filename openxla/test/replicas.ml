open! Core
open! Ox
open! Expect_test_helpers_core
open Stdlib.Bigarray
open Openxla

(* Keep CUDA's one-time device and compiler diagnostics outside the expectations. *)
let client =
  Backend.load "../native/libopenxla.so";
  match Sys.getenv "OPENXLA_TEST_REPLICAS_GPU" with
  | Some "1" -> Client.gpus ~devices:[: 0; 1 :] ~memory_fraction:0.1 ()
  | _ -> Client.cpus ~count:2
;;

let id_program =
  let id = Op.replica_id (Builder.create "replica_ids") in
  Computation.tuple_iarray [: id; Op.all_reduce_sum id :]
;;

let id_executable = Executable.compile_replicated client id_program
let host values = genarray_of_array1 (Array1.of_array float32 c_layout values)

let upload client ~device values : Buffer.t @ unique =
  Buffer.of_bigarray ~device client (host values)
;;

let read (b @ local) =
  let a = array1_of_genarray (Buffer.to_bigarray b ~kind:float32) in
  Array.init (Array1.dim a) ~f:(fun i -> a.{i})
;;

let describe (b @ local) =
  let device = Buffer.device b in
  let values = read b in
  let donated_parameter = Buffer.donated_parameter b in
  [%message (device : int) (values : float array) (donated_parameter : int option)]
;;

let build_sum client =
  let builder = Builder.create "sum" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 2 :]) in
  Op.all_reduce_sum x
  |> Computation.build ~aliases:[ { parameter = 0; output = 0 } ]
  |> Executable.compile_replicated client
;;

let%expect_test "replica IDs and results follow local device order" =
  print_s
    [%message (Client.local_device_count client : int) (Client.device_count client : int)];
  [%expect
    {|
    (("Client.local_device_count client" 2)
     ("Client.device_count client"       2))
    |}];
  let read_ids =
    Array.map ~f:(fun b -> Genarray.get (Buffer.to_bigarray b ~kind:int64) [||])
  in
  let ids =
    Executable.run_replicated id_executable [: [::]; [::] :] |> Array.map ~f:read_ids
  in
  print_s [%sexp (ids : int64 array array)];
  [%expect {|
    ((0 1)
     (1 1))
    |}];
  let single = Executable.compile client id_program in
  print_s [%sexp (read_ids (Executable.run single [||]) : int64 array)];
  [%expect {| (0 0) |}];
  Buffer.with_scope (fun scope ->
    let x = Buffer.of_bigarray_in scope client (host [| 1.; -3. |]) in
    let y = Buffer.of_bigarray_in ~device:1 scope client (host [| 10.; 4. |]) in
    let inputs = stack_ [: [: x :]; [: y :] :] in
    let outputs = Executable.run_replicated (build_sum client) inputs in
    Array.iter outputs ~f:(Array.iter ~f:(fun b -> print_s (describe b)));
    print_s [%message (read x : float array) (read y : float array)]);
  [%expect
    {|
    ((device 0) (values (11 1)) (donated_parameter ()))
    ((device 1) (values (11 1)) (donated_parameter ()))
    (("read x" (1  -3))
     ("read y" (10 4)))
    |}]
;;

let%expect_test "all-gather and directed sends use global replica order" =
  let x =
    Op.parameter (Builder.create "exchange") ~index:0 (Shape.create_iarray F32 [: 2 :])
  in
  let gather = Op.all_gather x ~axis:(-1) ~replicas:2 in
  let shard = Op.reduce_scatter_sum x ~axis:(-1) ~replicas:2 in
  let swap = Op.collective_permute x ~targets:[: Some 1; Some 0 :] in
  let send = Op.collective_permute x ~targets:[: Some 1; None :] in
  let e =
    Computation.tuple_iarray [: gather; swap; send; shard :]
    |> Executable.compile_replicated client
  in
  Buffer.with_scope (fun scope ->
    let x = Buffer.of_bigarray_in scope client (host [| 1.; -3. |]) in
    let y = Buffer.of_bigarray_in ~device:1 scope client (host [| 10.; 4. |]) in
    let results = Executable.run_replicated e (stack_ [: [: x :]; [: y :] :]) in
    Array.iter results ~f:(fun row ->
      let gather = read row.(0) in
      let swap = read row.(1) in
      let send = read row.(2) in
      let shard = read row.(3) in
      print_s
        [%message
          (gather : float array)
            (swap : float array)
            (send : float array)
            (shard : float array)]));
  [%expect
    {|
    ((gather (1 -3 10 4))
     (swap (10 4))
     (send (0  0))
     (shard (11)))
    ((gather (1 -3 10 4))
     (swap (1 -3))
     (send (1 -3))
     (shard (1)))
    |}]
;;

let%expect_test "three replicas exchange non-leading slices and rotate IDs" =
  let client = Client.cpus ~count:3 in
  let id = Op.replica_id (Builder.create "rotate") in
  let row = Op.reshape_iarray id [: 1; 1 :] in
  let gathered = Op.all_gather row ~axis:1 ~replicas:3 in
  let shard = Op.reduce_scatter_sum gathered ~axis:1 ~replicas:3 in
  let rotated = Op.collective_permute id ~targets:[: Some 1; Some 2; Some 0 :] in
  let e =
    Computation.tuple_iarray [: gathered; rotated; shard :]
    |> Executable.compile_replicated client
  in
  let results = Executable.run_replicated e [: [::]; [::]; [::] :] in
  Array.iter results ~f:(fun row ->
    let ids = Buffer.to_bigarray row.(0) ~kind:int64 in
    let ids = Array.init 3 ~f:(fun i -> Genarray.get ids [| 0; i |]) in
    let previous = Genarray.get (Buffer.to_bigarray row.(1) ~kind:int64) [||] in
    let shard = Genarray.get (Buffer.to_bigarray row.(2) ~kind:int64) [| 0; 0 |] in
    print_s [%message (ids : int64 array) (previous : int64) (shard : int64)]);
  [%expect
    {|
    ((ids (0 1 2))
     (previous 2)
     (shard    0))
    ((ids (0 1 2))
     (previous 0)
     (shard    3))
    ((ids (0 1 2))
     (previous 1)
     (shard    6))
    |}]
;;

let pairs = Replica_groups.create [: [: 2; 0 :]; [: 3; 1 :] :]

let%expect_test "group membership is a partition in the supplied order" =
  let members = Replica_groups.members pairs in
  let replicas = Replica_groups.replicas pairs in
  let size = Replica_groups.group_size pairs in
  let ranks =
    Iarray.init replicas ~f:(fun replica -> Replica_groups.rank pairs ~replica)
  in
  print_s [%message (members : int iarray iarray) (size : int) (ranks : int iarray)];
  [%expect
    {|
    ((members (
       (2 0)
       (3 1)))
     (size 2)
     (ranks (1 1 0 0)))
    |}];
  let reject members = require_does_raise (fun () -> Replica_groups.create members) in
  reject [::];
  [%expect {| (Invalid_argument "Openxla.Replica_groups: expected at least one group") |}];
  reject [: [::] :];
  [%expect {| (Invalid_argument "Openxla.Replica_groups: groups must be nonempty") |}];
  reject [: [: 0 :]; [: 1; 2 :] :];
  [%expect
    {| (Invalid_argument "Openxla.Replica_groups: groups must have equal sizes") |}];
  reject [: [: 0; 1 :]; [: 2; 1 :] :];
  [%expect {| (Invalid_argument "Openxla.Replica_groups: duplicate replica") |}];
  reject [: [: 1; 2 :] :];
  [%expect {| (Invalid_argument "Openxla.Replica_groups: replica out of range") |}];
  reject [: [: 0; -1 :] :];
  [%expect {| (Invalid_argument "Openxla.Replica_groups: replica out of range") |}];
  require_does_raise (fun () -> Replica_groups.rank pairs ~replica:4);
  [%expect {| (Invalid_argument "Openxla.Replica_groups: replica out of range") |}]
;;

let%expect_test "slices and directed sends follow group ranks on four CPUs" =
  let client = Client.cpus ~count:4 in
  let builder = Builder.create "pairs" in
  let id = Op.replica_id builder in
  let rank = Op.replica_rank builder ~groups:pairs in
  let sum = Op.all_reduce_sum ~groups:pairs id in
  let row = Op.reshape_iarray id [: 1 :] in
  let gather = Op.all_gather ~groups:pairs row ~axis:0 ~replicas:4 in
  let shard = Op.reduce_scatter_sum ~groups:pairs gather ~axis:(-1) ~replicas:4 in
  let send = Op.collective_permute ~groups:pairs id ~targets:[: Some 1; None :] in
  let singles = Replica_groups.create [: [: 1 :]; [: 2 :]; [: 0 :]; [: 3 :] :] in
  let own = Op.all_reduce_sum ~groups:singles id in
  let e =
    Computation.tuple_iarray [: rank; sum; gather; shard; send; own :]
    |> Executable.compile_replicated client
  in
  let results = Executable.run_replicated e [: [::]; [::]; [::]; [::] :] in
  Array.iteri results ~f:(fun replica row ->
    let get buffer index = Genarray.get (Buffer.to_bigarray buffer ~kind:int64) index in
    let rank = get row.(0) [||] in
    let sum = get row.(1) [||] in
    let gather = Array.init 2 ~f:(fun i -> get row.(2) [| i |]) in
    let shard = get row.(3) [| 0 |] in
    let sent = get row.(4) [||] in
    let own = get row.(5) [||] in
    print_s
      [%message
        (replica : int)
          (rank : int64)
          (sum : int64)
          (gather : int64 array)
          (shard : int64)
          (sent : int64)
          (own : int64)]);
  [%expect
    {|
    ((replica 0)
     (rank    1)
     (sum     2)
     (gather (2 0))
     (shard 0)
     (sent  2)
     (own   0))
    ((replica 1)
     (rank    1)
     (sum     4)
     (gather (3 1))
     (shard 2)
     (sent  3)
     (own   1))
    ((replica 2)
     (rank    0)
     (sum     2)
     (gather (2 0))
     (shard 4)
     (sent  0)
     (own   2))
    ((replica 3)
     (rank    0)
     (sum     4)
     (gather (3 1))
     (shard 6)
     (sent  0)
     (own   3))
    |}]
;;

let%expect_test "group size controls divisibility, global count constrains compilation" =
  let builder = Builder.create "group_mismatch" in
  let x = Op.constant builder (host [| 1.; 2.; 3. |]) in
  require_does_raise (fun () -> Op.all_gather ~groups:pairs x ~axis:0 ~replicas:2);
  [%expect
    {|
    (Invalid_argument
     "Openxla.Op: replica groups do not match the global replica count")
    |}];
  require_does_raise (fun () -> Op.reduce_scatter_sum ~groups:pairs x ~axis:0 ~replicas:4);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Reduce-scatter dimension must be divisible by the group size\")") |}];
  require_does_raise (fun () -> Op.collective_permute ~groups:pairs x ~targets:[: None :]);
  [%expect
    {|
    (Invalid_argument
     "Openxla.Op.collective_permute: expected one target per group member")
    |}];
  require_does_raise (fun () ->
    Op.collective_permute ~groups:pairs x ~targets:[: None; Some 2 :]);
  [%expect
    {| (Invalid_argument "Openxla.Op.collective_permute: group target out of range") |}];
  require_does_raise (fun () ->
    Op.collective_permute ~groups:pairs x ~targets:[: Some 0; Some 0 :]);
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: Duplicate replica target\")") |}];
  let program = Computation.build (Op.replica_rank builder ~groups:pairs) in
  require_does_raise (fun () -> Executable.compile_replicated client program);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: The computation requires a different number of replicas\")") |}]
;;

let%expect_test "a grouped sum in a branch constrains the outer replica count" =
  let builder = Builder.create "grouped_sum" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 2 :]) in
  let branch = Computation.tuple_iarray [: Op.all_reduce_sum ~groups:pairs x :] in
  let outer = Builder.create "choose_groups" in
  let x = Op.constant outer (host [| 1.; 2. |]) in
  let roots =
    Computation.conditional
      ~predicate:(Op.scalar_pred outer true)
      ~on_true:(branch, [: x :])
      ~on_false:(branch, [: x :])
  in
  let program = Computation.tuple_iarray roots in
  require_does_raise (fun () -> Executable.compile_replicated client program);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: The computation requires a different number of replicas\")") |}]
;;

let%expect_test "exchange columns for rows, then swap axes to recover the source" =
  let client = Client.cpus ~count:4 in
  let builder = Builder.create "exchange_blocks" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 4 :]) in
  let matrix = Op.reshape_iarray x [: 2; 2 :] in
  let exchange = Op.all_to_all ~groups:pairs ~replicas:4 in
  let columns = exchange matrix ~split_axis:(-1) ~concat_axis:0 in
  let restored = exchange columns ~split_axis:0 ~concat_axis:1 in
  let flat result = Op.reshape_iarray result [: 4 :] in
  let rows = exchange x ~split_axis:0 ~concat_axis:0 in
  let world = Op.all_to_all x ~split_axis:0 ~concat_axis:0 ~replicas:4 in
  print_endline (Shape.to_string (Op.shape columns));
  [%expect {| f32[4,1] |}];
  let e =
    Computation.tuple_iarray [: flat columns; flat restored; rows; world :]
    |> Executable.compile_replicated client
  in
  Buffer.with_scope (fun scope ->
    let input device = exclave_
      let values = Array.init 4 ~f:(fun i -> Float.of_int ((device * 10) + i)) in
      Buffer.of_bigarray_in ~device scope client (host values)
    in
    let inputs =
      stack_ [: [: input 0 :]; [: input 1 :]; [: input 2 :]; [: input 3 :] :]
    in
    let outputs = Executable.run_replicated e inputs in
    Array.iteri outputs ~f:(fun replica row ->
      let columns = read row.(0) in
      let restored = read row.(1) in
      let rows = read row.(2) in
      let world = read row.(3) in
      print_s
        [%message
          (replica : int)
            (columns : float array)
            (restored : float array)
            (rows : float array)
            (world : float array)]));
  [%expect
    {|
    ((replica 0)
     (columns  (21 23 1  3))
     (restored (0  1  2  3))
     (rows     (22 23 2  3))
     (world    (0  10 20 30)))
    ((replica 1)
     (columns  (31 33 11 13))
     (restored (10 11 12 13))
     (rows     (32 33 12 13))
     (world    (1  11 21 31)))
    ((replica 2)
     (columns  (20 22 0  2))
     (restored (20 21 22 23))
     (rows     (20 21 0  1))
     (world    (2  12 22 32)))
    ((replica 3)
     (columns  (30 32 10 12))
     (restored (30 31 32 33))
     (rows     (30 31 10 11))
     (world    (3  13 23 33)))
    |}]
;;

let%expect_test "all-to-all checks split and concat axes and binds empty exchanges" =
  let builder = Builder.create "empty_exchange" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 0; 3 :]) in
  let exchange = Op.all_to_all ~groups:pairs x ~replicas:4 in
  require_does_raise (fun () -> exchange ~split_axis:1 ~concat_axis:0);
  [%expect
    {|
    (Invalid_argument
     "Openxla.Op.all_to_all: split dimension must be divisible by the group size")
    |}];
  require_does_raise (fun () -> exchange ~split_axis:(-3) ~concat_axis:0);
  [%expect {| (Invalid_argument "Openxla.Op: axis out of range") |}];
  require_does_raise (fun () -> exchange ~split_axis:0 ~concat_axis:2);
  [%expect {| (Invalid_argument "Openxla.Op: axis out of range") |}];
  let y = exchange ~split_axis:0 ~concat_axis:1 in
  print_endline (Shape.to_string (Op.shape y));
  [%expect {| f32[0,6] |}];
  let program = Computation.build y in
  require_does_raise (fun () -> Executable.compile_replicated client program);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: The computation requires a different number of replicas\")") |}]
;;

let%expect_test "one replica gathers and scatters locally, missing sends return zeros" =
  let x = Op.constant (Builder.create "one") (host [| 2.; -3. |]) in
  let gathered = Op.all_gather x ~axis:0 ~replicas:1 in
  let shard = Op.reduce_scatter_sum gathered ~axis:0 ~replicas:1 in
  let absent = Op.collective_permute shard ~targets:[: None :] in
  let program = Computation.tuple_iarray [: shard; absent :] in
  let results = Executable.run (Executable.compile client program) [||] in
  let shard = read results.(0) in
  let absent = read results.(1) in
  print_s [%message (shard : float array) (absent : float array)];
  [%expect {|
    ((shard  (2 -3))
     (absent (0 0)))
    |}]
;;

let%expect_test "a branch's replica count is checked at compilation" =
  let builder = Builder.create "branch" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 2 :]) in
  let branch =
    Computation.tuple_iarray [: Op.reduce_scatter_sum x ~axis:0 ~replicas:2 :]
  in
  let outer = Builder.create "choose" in
  let x = Op.constant outer (host [| 1.; 2. |]) in
  let roots =
    Computation.conditional
      ~predicate:(Op.scalar_pred outer true)
      ~on_true:(branch, [: x :])
      ~on_false:(branch, [: x :])
  in
  let program = Computation.tuple_iarray roots in
  require_does_raise (fun () -> Executable.compile client program);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: The computation requires a different number of replicas\")") |}]
;;

let%expect_test "reject invalid exchanges before launching a collective" =
  let x =
    Op.parameter
      (Builder.create "invalid_exchange")
      ~index:0
      (Shape.create_iarray F32 [: 0 :])
  in
  require_does_raise (fun () -> Op.all_gather x ~axis:0 ~replicas:0);
  [%expect
    {| (Invalid_argument "Openxla.Op: expected a positive 32-bit replica count") |}];
  require_does_raise (fun () -> Op.all_gather x ~axis:1 ~replicas:2);
  [%expect {| (Invalid_argument "Openxla.Op: axis out of range") |}];
  let xs = Op.constant (Builder.create "odd") (host [| 1.; 2.; 3. |]) in
  require_does_raise (fun () -> Op.reduce_scatter_sum xs ~axis:0 ~replicas:2);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Reduce-scatter dimension must be divisible by the replica count\")") |}];
  let mask = Op.eq xs xs in
  require_does_raise (fun () -> Op.reduce_scatter_sum mask ~axis:0 ~replicas:1);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Reduce-scatter sum requires a numeric operand\")") |}];
  require_does_raise (fun () -> Op.collective_permute x ~targets:[::]);
  [%expect {| (Invalid_argument "Openxla: invalid replica count") |}];
  require_does_raise (fun () -> Op.collective_permute x ~targets:[: Some (-1); None :]);
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: Replica target out of range\")") |}];
  require_does_raise (fun () -> Op.collective_permute x ~targets:[: Some 1; Some 1 :]);
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: Duplicate replica target\")") |}];
  let empty =
    Op.all_gather x ~axis:0 ~replicas:2 |> Op.reduce_scatter_sum ~axis:0 ~replicas:2
  in
  print_endline (Shape.to_string (Op.shape empty));
  [%expect {| f32[0] |}];
  require_does_raise (fun () -> Op.collective_permute x ~targets:[: Some 0 :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Collectives require different replica counts\")") |}];
  let program = Computation.build empty in
  require_does_raise (fun () -> Executable.compile client program);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: The computation requires a different number of replicas\")") |}]
;;

let%expect_test "donated and retained inputs across consecutive collectives" =
  let e = build_sum client in
  let a = upload client ~device:0 [| 1.; -3. |] in
  let b = upload client ~device:1 [| 10.; 4. |] in
  let first = Executable.run_replicated_donating_async e [ [ Donate a ]; [ Donate b ] ] in
  match first with
  | [ [ x ]; [ y ] ] ->
    print_s (describe (borrow_ x));
    print_s (describe (borrow_ y));
    [%expect
      {|
      ((device 0) (values (11 1)) (donated_parameter (0)))
      ((device 1) (values (11 1)) (donated_parameter (0)))
      |}];
    let saved = Buffer.retain (borrow_ x) in
    let second = Executable.run_replicated_donating e [ [ Donate x ]; [ Donate y ] ] in
    Buffer.with_release saved (fun b -> print_s (describe b));
    [%expect {| ((device 0) (values (11 1)) (donated_parameter (0))) |}];
    (match second with
     | [ [ a ]; [ b ] ] ->
       Buffer.with_release a (fun a -> print_s (describe a));
       Buffer.with_release b (fun b -> print_s (describe b))
     | _ -> failwith "Expected a sum for each replica");
    [%expect
      {|
      ((device 0) (values (22 2)) (donated_parameter ()))
      ((device 1) (values (22 2)) (donated_parameter ()))
      |}]
  | _ -> failwith "Expected a sum for each replica"
;;

let%expect_test "chaining pending outputs and borrowing a column" =
  let e = build_sum client in
  let input = upload client ~device:0 [| 1.; -3. |] in
  let rec step count (rows @ unique) : Buffer.t list list @ unique =
    let outputs = Executable.run_replicated_donating_async e rows in
    if count = 1
    then outputs
    else (
      match outputs with
      | [ [ x ]; [ y ] ] -> step (count - 1) [ [ Donate x ]; [ Donate y ] ]
      | _ -> failwith "Expected a sum for each replica")
  in
  let outputs =
    step 8 [ [ Borrow input ]; [ Donate (upload client ~device:1 [| 10.; 4. |]) ] ]
  in
  (match outputs with
   | [ [ x ]; [ y ] ] ->
     Buffer.await_ready (borrow_ y);
     Buffer.with_release x (fun x -> print_s (describe x));
     Buffer.with_release y (fun y -> print_s (describe y))
   | _ -> failwith "Expected a sum for each replica");
  [%expect
    {|
    ((device 0) (values (1408 128)) (donated_parameter (0)))
    ((device 1) (values (1408 128)) (donated_parameter (0)))
    |}];
  print_s (describe input);
  [%expect {| ((device 0) (values (1 -3)) (donated_parameter ())) |}]
;;

let%expect_test "multiple arguments, aliases and output order" =
  let builder = Builder.create "paired" in
  let input index = Op.parameter builder ~index (Shape.create_iarray F32 [: 2 :]) in
  let x = input 0
  and y = input 1 in
  let aliases =
    [ { Computation.parameter = 1; output = 0 }
    ; { Computation.parameter = 0; output = 1 }
    ]
  in
  let program = Computation.tuple ~aliases [| Op.neg y; Op.all_reduce_sum x |] in
  let e = Executable.compile_replicated client program in
  let a = upload client ~device:0 [| 1.; -3. |] in
  let b = upload client ~device:0 [| 6.; 5. |] in
  let c = upload client ~device:1 [| 10.; 4. |] in
  let d = upload client ~device:1 [| 2.; 1. |] in
  let outputs =
    Executable.run_replicated_donating
      e
      [ [ Donate a; Donate b ]; [ Borrow c; Donate d ] ]
  in
  (match outputs with
   | [ [ y0; x0 ]; [ y1; x1 ] ] ->
     let show (x @ unique) = Buffer.with_release x (fun x -> print_s (describe x)) in
     show y0;
     show x0;
     show y1;
     show x1
   | _ -> failwith "Expected two results for each replica");
  [%expect
    {|
    ((device 0) (values (-6 -5)) (donated_parameter (1)))
    ((device 0) (values (11 1)) (donated_parameter ()))
    ((device 1) (values (-2 -1)) (donated_parameter (1)))
    ((device 1) (values (11 1)) (donated_parameter ()))
    |}];
  print_s (describe c);
  [%expect {| ((device 1) (values (10 4)) (donated_parameter ())) |}]
;;

let%expect_test "validation checks all replicas before launching any collective" =
  require_does_raise (fun () -> Client.cpus ~count:0);
  [%expect {| (Invalid_argument "Openxla: expected at least one CPU device") |}];
  require_does_raise (fun () -> Client.gpus ~devices:[: 0; 0 :] ());
  [%expect {| (Invalid_argument "Openxla: GPU ordinals must be increasing") |}];
  require_does_raise (fun () -> upload client ~device:2 [| 2. |]);
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: Local device index out of range\")") |}];
  let e = build_sum client in
  let x = upload client ~device:0 [| 1.; 2. |] in
  let y = upload client ~device:1 [| 3.; 4. |] in
  require_does_raise (fun () -> Executable.run_replicated e [: [: x :] :]);
  [%expect {| (Invalid_argument "Openxla: incorrect number of local replicas") |}];
  require_does_raise (fun () -> Executable.run_replicated e [: [: x :]; [::] :]);
  [%expect {| (Invalid_argument "Openxla: incorrect number of executable arguments") |}];
  require_does_raise (fun () -> Executable.run_replicated e [: [: y :]; [: x :] :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Buffer is on a different device from the executable\")") |}];
  require_does_raise (fun () ->
    Executable.run_replicated_donating
      e
      [ [ Donate (Buffer.retain x) ]; [ Donate (upload client ~device:1 [| 3. |]) ] ]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Argument element type or dimensions do not match the computation\")") |}];
  print_s [%message (Buffer.reference_count x : int) (read x : float array)];
  [%expect {| (("Buffer.reference_count x" 1) ("read x" (1 2))) |}];
  let other = upload (Client.cpu ()) ~device:0 [| 1.; 2. |] in
  require_does_raise (fun () -> Executable.run_replicated e [: [: other :]; [: y :] :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Buffer belongs to a different client\")") |}]
;;
