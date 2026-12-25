open! Core
open! Fox_core

let forward (features, edges) =
  let nodes =
    match Value.dims features, Value.dims edges with
    | [: nodes; 3 :], [: 2; _ :] when nodes > 0 -> nodes
    | features, edges ->
      raise_s
        [%message
          "GCN expects N×3 features and a 2×E edge list"
            (features : int iarray)
            (edges : int iarray)]
  in
  let row i =
    Value.gather edges ~dim:0 ~indices:(Value.of_tensor (Tensor.of_lit Int64 i))
  in
  let u = row 0L
  and v = row 1L in
  let loops = Value.indices (Iarray.init nodes ~f:Fn.id) in
  let sources = Value.concat [ u; v; loops ] ~dim:0 in
  let targets = Value.concat [ v; u; loops ] ~dim:0 in
  let aggregate messages =
    Value.scatter_add messages ~dim:0 ~indices:targets ~size:nodes
  in
  let sqrt_degree =
    Value.broadcast (Value.of_float 1.) ~dims:(Value.dims targets)
    |> aggregate
    |> Value.reshape ~dims:[: nodes; 1 :]
    |> Value.sqrt
  in
  (* Dividing at both endpoints gives each message weight 1 / sqrt(d_src * d_dst). Every
     node has positive degree thanks to its self-loop. *)
  let normalize x = Value.div x (Value.broadcast sqrt_degree ~dims:(Value.dims x)) in
  let convolve ~seed ~width x =
    Layers.linear ~bias:false ~seed ~width x
    |> normalize
    |> Value.gather ~dim:0 ~indices:sources
    |> aggregate
    |> normalize
  in
  let hidden = convolve ~seed:5 ~width:4 features in
  Value.maximum hidden (Value.broadcast (Value.of_float 0.) ~dims:(Value.dims hidden))
  |> convolve ~seed:6 ~width:2
;;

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
  { Model.summary = "Two-layer graph convolutional network for six nodes, one isolated"
  ; input = features, Value.of_tensor edges
  ; forward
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

let%test_unit "edge order is immaterial and rewiring only affects connected nodes" =
  let classify edges =
    eval ~f:(fun () -> forward (features, Value.of_tensor edges)) |> Value.to_tensor_exn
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
