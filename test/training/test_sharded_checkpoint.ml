open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core
module Layout = Sharding.Tree
module Sharded = Fox_checkpoint.Sharded

let with_snapshot ~f =
  let dir = Filename_unix.temp_dir "sharded" ".ckpt" in
  let rec remove path =
    if Sys_unix.is_directory_exn path
    then (
      List.iter (Sys_unix.ls_dir path) ~f:(fun file -> remove (Filename.concat path file));
      Core_unix.rmdir path)
    else Core_unix.unlink path
  in
  Exn.protect
    ~f:(fun () -> f (Filename.concat dir "snapshot"))
    ~finally:(fun () -> remove dir)
;;

let show_error ~path result =
  let rec sanitize (sexp : Sexp.t) =
    match sexp with
    | Atom s -> Sexp.Atom (String.substr_replace_all s ~pattern:path ~with_:"snapshot")
    | List xs -> List (List.map xs ~f:sanitize)
  in
  match result with
  | Error error -> Error.sexp_of_t error |> sanitize |> print_s
  | Ok _ -> print_endline "Unexpected success"
;;

let four = Mesh.create ~axes:[: "row", 2; "column", 2 :] ~devices:[: 2; 0; 3; 1 :]
let two = Mesh.create ~axes:[: "model", 2 :] ~devices:[: 1; 0 :]

let leaf mesh ~type_ ~dims ~axes =
  Sharding.create ~padding:`Zero mesh ~global:{ Shape.type_; dims } ~axes |> Layout.leaf
;;

module State = struct
  type t =
    { weights : Value.t [@shape [ rows; columns ]]
    ; mask : Value.t [@shape [ rows ]]
    ; counter : Value.t [@shape []]
    ; temperature : Value.t [@shape []]
    ; gain : Value.t [@shape [ columns ]]
    }
  [@@deriving fox, sexp_of]
end

let layout mesh ~rows ~columns =
  Layout.node
    [ "weights", leaf mesh ~type_:(T Float32) ~dims:[: 3; 5 :] ~axes:[: rows; columns :]
    ; "mask", leaf mesh ~type_:(T Bool) ~dims:[: 3 :] ~axes:[: rows :]
    ; "counter", leaf mesh ~type_:(T Int64) ~dims:[::] ~axes:[::]
    ; "temperature", leaf mesh ~type_:(T Float) ~dims:[::] ~axes:[::]
    ; "gain", leaf mesh ~type_:(T Bfloat16) ~dims:[: 5 :] ~axes:[: columns :]
    ]
;;

let source = layout four ~rows:(Some "row") ~columns:(Some "column")
let target = layout two ~rows:None ~columns:(Some "model")

let state : State.t =
  { weights =
      Tensor.init Float32 ~dims:[: 3; 5 :] ~f:(fun i ->
        Float32.of_int (1 + (5 * i.:(0)) + i.:(1)))
      |> Value.of_tensor
  ; mask = Value.of_tensor (Tensor.of_list Bool [ true; true; true ])
  ; counter = Value.of_i64 #701L
  ; temperature = Value.of_f64 #0.5
  ; gain =
      Tensor.init Bfloat16 ~dims:[: 5 :] ~f:(fun i ->
        Bfloat16.of_float (Float.of_int i.:(0)))
      |> Value.of_tensor
  }
;;

let local ~replica =
  State.tree_of_t state |> Layout.partition source ~replica |> State.t_of_tree
;;

let%expect_test "four writers, two readers with new axes, all dtypes and zero padding" =
  with_snapshot ~f:(fun path ->
    let plan = Sharded.plan ~path ~layout:source ~step:69 ~seed:(-2) in
    Sharded.prepare plan;
    let client = Openxla.Client.cpus ~count:4 in
    Exn.protect
      ~finally:(fun () -> Openxla.Client.shutdown client)
      ~f:(fun () ->
        let states = Fox_jit.device_put_sharded (module State) ~client local in
        Exn.protect
          ~finally:(fun () ->
            Iarray.iter states ~f:(fun state ->
              State.tree_of_t state |> Value_tree.flatten |> List.iter ~f:Fox_jit.release))
          ~f:(fun () ->
            List.iter [ 3; 2; 0; 1 ] ~f:(fun replica ->
              Sharded.write plan (module State) ~replica states.:(replica))));
    Sharded.publish plan;
    let files =
      Iarray.init 4 ~f:(fun replica ->
        Filename.concat path [%string "replica-%{replica#Int}"]
        |> Sys_unix.ls_dir
        |> List.count ~f:(String.is_suffix ~suffix:".fox"))
    in
    print_s [%message (files : int iarray)];
    [%expect {| (files (2 1 5 2)) |}];
    let show replica =
      let ~step, ~seed, ~state =
        Sharded.load_exn (module State) ~path ~layout:target ~replica
      in
      print_s [%message (step : int) (seed : int) (state : State.t)]
    in
    show 1;
    [%expect
      {|
      ((step 69)
       (seed -2)
       (state (
         (weights (
           Tensor
           ((1  2  3)
            (6  7  8)
            (11 12 13))
           (dims (3 3))
           (type_ Float32)))
         (mask (Tensor (true true true) (dims (3)) (type_ Bool)))
         (counter     (Tensor 701 Int64))
         (temperature (Tensor 0.5 Float))
         (gain (Tensor (0 1 2) (dims (3)) (type_ Bfloat16))))))
      |}];
    show 0;
    [%expect
      {|
      ((step 69)
       (seed -2)
       (state (
         (weights (
           Tensor
           ((4  5  0)
            (9  10 0)
            (14 15 0))
           (dims (3 3))
           (type_ Float32)))
         (mask (Tensor (true true true) (dims (3)) (type_ Bool)))
         (counter     (Tensor 701 Int64))
         (temperature (Tensor 0.5 Float))
         (gain (Tensor (3 4 0) (dims (3)) (type_ Bfloat16))))))
      |}])
;;

let%expect_test "only a complete, consistent snapshot is published" =
  with_snapshot ~f:(fun path ->
    let create seed = Sharded.plan ~path ~layout:source ~step:4 ~seed in
    let plan = create 7 in
    let write plan replica =
      Sharded.write plan (module State) ~replica (local ~replica)
    in
    Sharded.prepare plan;
    require_does_raise (fun () -> write (create 5) 2);
    [%expect {| "Workers disagree on the sharded checkpoint plan" |}];
    write plan 2;
    require_does_raise (fun () -> write plan 2);
    [%expect {| ("Checkpoint replica has already started writing" (replica 2)) |}];
    require_does_raise (fun () -> Sharded.publish plan);
    [%expect {| ("Incomplete checkpoint replica" (replica 0)) |}];
    let published () =
      let readable =
        Sharded.load (module State) ~path ~layout:target ~replica:1 |> Or_error.is_ok
      in
      print_s [%message (readable : bool)]
    in
    published ();
    [%expect {| (readable false) |}];
    List.iter [ 1; 0; 3 ] ~f:(write plan);
    published ();
    [%expect {| (readable false) |}];
    Sharded.publish plan;
    published ();
    [%expect {| (readable true) |}])
;;

let%expect_test "only intersecting slices are read, including partial rows and empty \
                 ranks"
  =
  with_snapshot ~f:(fun path ->
    let mesh = Mesh.create ~axes:[: "source", 4 :] ~devices:[: 2; 0; 3; 1 :] in
    let dims = [: 2; 5 :] in
    let source = leaf mesh ~type_:(T Int64) ~dims ~axes:[: None; Some "source" :] in
    let layout = leaf two ~type_:(T Int64) ~dims ~axes:[: None; Some "model" :] in
    let x =
      Tensor.init Int64 ~dims ~f:(fun i -> Int64.of_int (1 + (5 * i.:(0)) + i.:(1)))
    in
    let plan = Sharded.plan ~path ~layout:source ~step:1 ~seed:0 in
    Sharded.prepare plan;
    Iarray.iter (Mesh.devices mesh) ~f:(fun replica ->
      let value =
        Value_tree.of_value (Value.of_tensor x)
        |> Layout.partition source ~replica
        |> Value_tree.to_value_exn
      in
      Sharded.write plan (module Value) ~replica value);
    Sharded.publish plan;
    let show replica =
      match Sharded.load (module Value) ~path ~layout ~replica with
      | Ok (~step:_, ~seed:_, ~state) -> print_s [%sexp (state : Value.t)]
      | Error _ as error -> show_error ~path error
    in
    show 0;
    [%expect
      {|
      (Tensor
        ((4 5  0)
         (9 10 0))
        (dims (2 3))
        (type_ Int64))
      |}];
    let empty = Sys_unix.ls_dir (Filename.concat path "replica-1") in
    print_s [%message (empty : string list)];
    [%expect {| (empty (done)) |}];
    let file = Filename.concat path "replica-3/0.fox" in
    Out_channel.with_file file ~append:true ~f:(fun out ->
      Out_channel.output_char out 'x');
    show 1;
    [%expect
      {|
      (Tensor
        ((1 2 3)
         (6 7 8))
        (dims (2 3))
        (type_ Int64))
      |}];
    show 0;
    [%expect
      {|
      ((Fox_checkpoint.Sharded.load
         (path    snapshot)
         (replica 0))
       ("Unexpected checkpoint shard size"
         (path     snapshot/replica-3/0.fox)
         (expected 16)))
      |}])
;;

let%expect_test "the global schema and the exact slice cover are checked before reads" =
  with_snapshot ~f:(fun path ->
    let plan = Sharded.plan ~path ~layout:source ~step:1 ~seed:0 in
    Sharded.prepare plan;
    Iarray.iter (Mesh.devices four) ~f:(fun replica ->
      Sharded.write plan (module State) ~replica (local ~replica));
    Sharded.publish plan;
    let wrong = leaf two ~type_:(T Float32) ~dims:[: 3; 5 :] ~axes:[: None; None :] in
    Sharded.load (module Value) ~path ~layout:wrong ~replica:0 |> show_error ~path;
    [%expect
      {|
      ((Fox_checkpoint.Sharded.load
         (path    snapshot)
         (replica 0))
       "Sharded checkpoint field names, global shapes or types differ")
      |}];
    let module Counter = struct
      type t = { counter : Value.t [@shape []] } [@@deriving fox]
    end
    in
    Sharded.load (module Counter) ~path ~layout:target ~replica:0 |> show_error ~path;
    [%expect
      {|
      ((Fox_checkpoint.Sharded.load
         (path    snapshot)
         (replica 0))
       ("Sharding: unexpected tensor tree"
         (expected (
           Node (
             (counter (Leaf ((dims ()) (type_ Int64))))
             (gain (Leaf ((dims (3)) (type_ Bfloat16))))
             (mask (Leaf ((dims (3)) (type_ Bool))))
             (temperature (Leaf ((dims ()) (type_ Float))))
             (weights (Leaf ((dims (3 3)) (type_ Float32)))))))
         (actual (Node ((counter (Leaf ((dims ()) (type_ Int64)))))))))
      |}];
    let manifest = Filename.concat path "manifest.sexp" in
    let original = In_channel.read_all manifest |> Sexp.of_string in
    let rec drop_leaf (x : Sexp.t) =
      match x with
      | List [ Atom "leaves"; List leaves ] ->
        Sexp.List [ Atom "leaves"; List (List.drop_last_exn leaves) ]
      | List children -> List (List.map children ~f:drop_leaf)
      | Atom _ -> x
    in
    Out_channel.write_all manifest ~data:(Sexp.to_string_mach (drop_leaf original));
    Sharded.load (module State) ~path ~layout:target ~replica:0 |> show_error ~path;
    [%expect
      {|
      ((Fox_checkpoint.Sharded.load
         (path    snapshot)
         (replica 0))
       ("Sharded checkpoint leaf count differs"
         (expected 5)
         (actual   4)))
      |}];
    let rec displace (x : Sexp.t) =
      match x with
      | List [ Atom "offsets"; List (_ :: rest) ] ->
        Sexp.List [ Atom "offsets"; List (Atom "100" :: rest) ]
      | List children -> List (List.map children ~f:displace)
      | Atom _ -> x
    in
    let broken = displace original in
    Out_channel.write_all manifest ~data:(Sexp.to_string_mach broken);
    Sharded.load (module State) ~path ~layout:target ~replica:0 |> show_error ~path;
    [%expect
      {|
      ((Fox_checkpoint.Sharded.load
         (path    snapshot)
         (replica 0))
       ("Inconsistent sharded checkpoint slices" (path (gain))))
      |}])
;;

let%expect_test "an older layout can be repartitioned on a new dimension" =
  let round_trip ~dims =
    with_snapshot ~f:(fun path ->
      let make mesh ~axes = leaf mesh ~type_:(T Int64) ~dims ~axes in
      let source = make four ~axes:[: Some "row"; None; Some "column" :] in
      let target = make two ~axes:[: None; Some "model"; None :] in
      let global =
        Tensor.init Int64 ~dims ~f:(fun i ->
          Int64.of_int (1 + (100 * i.:(0)) + (10 * i.:(1)) + i.:(2)))
        |> Value.of_tensor
        |> Value_tree.of_value
      in
      let shard layout ~replica =
        Layout.partition layout ~replica global |> Value_tree.to_value_exn
      in
      let plan = Sharded.plan ~path ~layout:source ~step:1 ~seed:0 in
      Sharded.prepare plan;
      Iarray.iter (Mesh.devices four) ~f:(fun replica ->
        Sharded.write plan (module Value) ~replica (shard source ~replica));
      Sharded.publish plan;
      let match_direct_slice =
        Iarray.map (Mesh.devices two) ~f:(fun replica ->
          let ~step:_, ~seed:_, ~state =
            Sharded.load_exn (module Value) ~path ~layout:target ~replica
          in
          Tensor.allclose
            (Value.to_tensor_exn state)
            (Value.to_tensor_exn (shard target ~replica)))
      in
      print_s [%message (dims : int iarray) (match_direct_slice : bool iarray)])
  in
  round_trip ~dims:[: 7; 5; 3 :];
  [%expect {| ((dims (7 5 3)) (match_direct_slice (true true))) |}];
  round_trip ~dims:[: 2; 0; 5 :];
  [%expect {| ((dims (2 0 5)) (match_direct_slice (true true))) |}]
;;

let%expect_test "an empty trailing dimension needs no bytes, even for a wide prefix" =
  with_snapshot ~f:(fun path ->
    let dims = [: (Int.max_value / 8) + 1; 0 :] in
    let layout = leaf two ~type_:(T Float) ~dims ~axes:[: None; None :] in
    let empty = Tensor.zeros ~dims |> Value.of_tensor in
    let plan = Sharded.plan ~path ~layout ~step:0 ~seed:7 in
    Sharded.prepare plan;
    Iarray.iter (Mesh.devices two) ~f:(fun replica ->
      Sharded.write plan (module Value) ~replica empty);
    Sharded.publish plan;
    match Sharded.load (module Value) ~path ~layout ~replica:0 with
    | Error _ as error -> show_error ~path error
    | Ok (~step:_, ~seed:_, ~state) ->
      let length = Tensor.length (Value.to_tensor_exn state) in
      let same_shape = Iarray.equal Int.equal (Value.dims state) dims in
      print_s [%message (same_shape : bool) (length : int)]);
  [%expect {|
    ((same_shape true)
     (length     0))
    |}]
;;
