open! Core
open! Fox_core
open! Fox_datasets

let%fox classify
  ~(hidden_width : (int[@static]))
  ~(classes : (int[@static]))
  (params : (Layers.params[@static]))
  ((~features, ~indices:edges) :
    features:(Value.t[@shape [ nodes; channels ]])
    * indices:(Value.t[@shape [ 2; edge_count ]]))
  : (Value.t[@shape [ nodes; classes ]])
  =
  let dims = Value.dims features in
  let nodes = dims.:(0) in
  if nodes = 0 || dims.:(1) = 0
  then raise_s [%message "GCN expects a nonempty feature matrix" (dims : int iarray)];
  let row i = Value.gather edges ~dim:0 ~indices:(Value.of_i64 i) in
  let u = row #0L
  and v = row #1L in
  let loops = Value.indices (Iarray.init nodes ~f:Fn.id) in
  let sources : (Value.t[@shape [ (2 * edge_count) + nodes ]]) =
    Value.concat [ u; v; loops ] ~dim:0
  in
  let targets : (Value.t[@shape [ (2 * edge_count) + nodes ]]) =
    Value.concat [ v; u; loops ] ~dim:0
  in
  let aggregate messages =
    Value.scatter_add messages ~dim:0 ~indices:targets ~size:nodes
  in
  let sqrt_degree =
    Value.broadcast (Value.scalar_like features 1.) ~dims:(Value.dims targets)
    |> aggregate
    |> Value.reshape ~dims:[: nodes; 1 :]
    |> Value.sqrt
  in
  (* Dividing at both endpoints gives each message weight 1 / sqrt(d_src * d_dst). Every
     node has positive degree thanks to its self-loop. *)
  let normalize x = Value.div x (Value.broadcast sqrt_degree ~dims:(Value.dims x)) in
  let convolve ~seed ~width x =
    (Layers.linear ~bias:false ~seed ~width params [@fox]) x
    |> normalize
    |> Value.gather ~dim:0 ~indices:sources
    |> aggregate
    |> normalize
  in
  let hidden : (Value.t[@shape [ nodes; hidden_width ]]) =
    convolve ~seed:5 ~width:hidden_width features
  in
  (Fox_nn.relu [@fox]) hidden |> convolve ~seed:6 ~width:classes
;;

let forward ~params = classify ~hidden_width:4 ~classes:2 params

let features =
  Tensor.of_list2_exn
    Float
    [ [ 1.; 0.; 0.5 ]
    ; [ 0.; 1.; 0.25 ]
    ; [ 0.5; 0.75; 1. ]
    ; [ 1.; 0.25; 0. ]
    ; [ 0.25; 0.; 1. ]
    ; [ 0.; 0.5; 1. ]
    ]
  |> Value.of_tensor
;;

let edges = Tensor.of_list2_exn Int64 [ [ 0L; 0L; 0L; 2L; 3L ]; [ 1L; 2L; 3L; 3L; 4L ] ]

let example =
  { Model.summary = "Two-layer graph convolutional network for node classification"
  ; input = ~features, ~indices:(Value.of_tensor edges)
  ; forward = forward ~params:Layers.weight
  ; expected =
      (* Float64 PyTorch reference using a dense normalized adjacency matrix. *)
      Tensor.of_list2_exn
        Float
        [ [ -0.02098770440444377; -0.0250165312126273 ]
        ; [ -0.017698881683336692; -0.02752614928997083 ]
        ; [ -0.01690296964268467; -0.017146137487368655 ]
        ; [ -0.01666758604216943; -0.013987131872744696 ]
        ; [ -0.007212078506764405; -0.0027251055417880877 ]
        ; [ -0.00048749999999999965; -0.030425 ]
        ]
  }
;;

let edge_list pairs =
  let sources, targets = List.unzip pairs in
  let row = List.map ~f:Int64.of_int in
  Tensor.of_list2_exn Int64 [ row sources; row targets ] |> Value.of_tensor
;;

let neighborhoods ~offset ~signal links =
  (* Each five-node component has one marked node. Its signal must reach the other four
     nodes, which have identical features, in at most two graph convolutions. *)
  let groups = 6 in
  let nodes = groups * 5 in
  let label node = ((node / 5) + offset) % 2 in
  let features =
    Tensor.init Float32 ~dims:[: nodes; 3 :] ~f:(fun i ->
      let node = i.:(0) in
      let channel = i.:(1) in
      if channel = 2
      then 0.125s
      else if node % 5 = offset && channel = label node
      then signal
      else 0.0s)
  in
  let edges =
    List.concat_map (List.range 0 groups) ~f:(fun group ->
      let node i = (5 * group) + ((i + offset) % 5) in
      List.map links ~f:(fun (u, v) -> node u, node v))
    |> edge_list
  in
  let labels =
    Tensor.init Int64 ~dims:[: nodes :] ~f:(fun i -> Int64.of_int (label i.:(0)))
  in
  ( ~inputs:(~features:(Value.of_tensor features), ~indices:edges)
  , ~targets:(Training.labels ~classes:2 labels) )
;;

let training =
  let batch = neighborhoods ~offset:0 ~signal:3.0s [ 0, 1; 1, 2; 1, 3; 0, 4; 3, 4 ] in
  { Training.forward
  ; train = (fun _ -> batch)
  ; validation = neighborhoods ~offset:1 ~signal:4.0s [ 0, 2; 0, 3; 2, 4; 3, 1; 2, 3 ]
  ; steps = 80
  ; learning_rate = 0.03
  }
;;

module Cora = struct
  let classes = 7

  let papers content =
    let rows = String.split_lines content in
    let words = 1433 in
    let features = Tensor.Typed.create Float32 ~dims:[: List.length rows; words :] 0.0s in
    let ids = String.Table.create () in
    let topics = String.Table.create () in
    let labels =
      List.mapi rows ~f:(fun node row ->
        let id, row = String.lsplit2_exn row ~on:'\t' in
        let fields, topic = String.rsplit2_exn row ~on:'\t' in
        Hashtbl.add_exn ids ~key:id ~data:node;
        let present =
          String.split fields ~on:'\t'
          |> List.filter_mapi ~f:(fun i -> function
            | "0" -> None
            | "1" -> Some i
            | _ -> invalid_arg "Cora: expected binary word features")
        in
        (* Normalize the bag of words so every nonempty row sums to one. *)
        let weight = Float32.(one / of_int (Int.max 1 (List.length present))) in
        List.iter present ~f:(fun i -> Tensor.Typed.set features [: node; i :] weight);
        Hashtbl.find_or_add topics topic ~default:(fun () -> Hashtbl.length topics))
      |> Array.of_list
    in
    ~features:(Value.of_typed_tensor features), ~ids, ~labels
  ;;

  let citations ids cites =
    (* The convolution adds both directions and self-loops. Keep each pair once. *)
    String.split_lines cites
    |> List.filter_map ~f:(fun row ->
      let source, target = String.lsplit2_exn row ~on:'\t' in
      let u = Hashtbl.find_exn ids source in
      let v = Hashtbl.find_exn ids target in
      if u = v then None else Some (Int.min u v, Int.max u v))
    |> List.dedup_and_sort ~compare:[%compare: int * int]
    |> edge_list
  ;;

  let targets labels =
    let nodes = Array.length labels in
    let train = Array.create ~len:nodes false in
    let counts = Array.create ~len:classes 0 in
    let random_state = Random.State.make [| 42 |] in
    List.permute ~random_state (List.range 0 nodes)
    |> List.iter ~f:(fun i ->
      let topic = labels.(i) in
      if counts.(topic) < 20
      then (
        train.(i) <- true;
        counts.(topic) <- counts.(topic) + 1));
    let labels_for ~training =
      Tensor.init Int64 ~dims:[: nodes :] ~f:(fun i ->
        let node = i.:(0) in
        if Bool.equal train.(node) training then Int64.of_int labels.(node) else -1L)
      |> Training.labels ~classes
    in
    ~train:(labels_for ~training:true), ~validation:(labels_for ~training:false)
  ;;
end

let dataset () =
  let ~content, ~cites = Datasets.cora () in
  let ~features, ~ids, ~labels = Cora.papers content in
  let graph = ~features, ~indices:(Cora.citations ids cites) in
  let ~train, ~validation = Cora.targets labels in
  let forward ~params = classify ~hidden_width:16 ~classes:Cora.classes params in
  { Training.forward
  ; train = (fun _ -> ~inputs:graph, ~targets:train)
  ; validation = ~inputs:graph, ~targets:validation
  ; steps = 50
  ; learning_rate = 0.03
  }
;;

let%expect_test "an edgeless graph still propagates each node's own features" =
  let empty = Tensor.indices [::] |> Tensor.reshape ~dims:[: 2; 0 :] |> Value.of_tensor in
  let logits =
    eval ~f:(fun () -> (example.forward [@fox]) (~features, ~indices:empty))
    |> Value.to_tensor_exn
  in
  (* Node 5 is also isolated in the reference graph. *)
  let isolated t = Tensor.left_slice t ~indices:[: 5 :] in
  print_s [%sexp (Tensor.dims logits : int iarray)];
  [%expect {| (6 2) |}];
  Expect_test_helpers_core.require
    (Tensor.allclose (isolated logits) (isolated example.expected))
;;

let%expect_test "classify checks the edge layout and requires nonempty features" =
  let invalid ~features ~edges =
    Expect_test_helpers_core.require_does_raise (fun () ->
      eval ~f:(fun () -> (example.forward [@fox]) (~features, ~indices:edges)))
  in
  invalid ~features ~edges:(Value.of_tensor (Tensor.transpose edges));
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function classify" (
      "Fox shape mismatch"
      (path arg1.indices)
      (axis 0)
      (dim (Const 2))
      (expected 2)
      (actual   5)))
    |}];
  let edges = Value.of_tensor edges in
  let empty dims = Value.of_tensor (Tensor.zeros ~dims) in
  invalid ~features:(empty [: 0; 3 :]) ~edges;
  [%expect {| ("GCN expects a nonempty feature matrix" (dims (0 3))) |}];
  invalid ~features:(empty [: 6; 0 :]) ~edges;
  [%expect {| ("GCN expects a nonempty feature matrix" (dims (6 0))) |}]
;;

let%test_unit "edge order is immaterial and rewiring only affects connected nodes" =
  let classify edges =
    eval ~f:(fun () ->
      (example.forward [@fox]) (~features, ~indices:(Value.of_tensor edges)))
    |> Value.to_tensor_exn
  in
  let logits = classify edges in
  let shuffled =
    Tensor.gather edges ~dim:1 ~indices:(Tensor.indices [: 4; 2; 0; 3; 1 :])
  in
  assert (Tensor.allclose logits (classify shuffled));
  let rewired =
    Tensor.of_list2_exn Int64 [ [ 2L; 0L; 0L; 2L; 3L ]; [ 1L; 2L; 3L; 3L; 4L ] ]
    |> classify
  in
  assert (not (Tensor.allclose logits rewired));
  let isolated logits = Tensor.left_slice logits ~indices:[: 5 :] in
  assert (Tensor.allclose (isolated logits) (isolated rewired))
;;
