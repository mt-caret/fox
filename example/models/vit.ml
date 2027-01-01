open! Core
open! Fox_core
open! Fox_datasets

let%fox patchify
  ~(size : (int[@static]))
  (images : (Value.t[@shape [ batch; height; width; channels ]]))
  : (Value.t[@shape [ batch; height / size * (width / size); size * size * channels ]])
  =
  (* Group the two patch coordinates before the two pixel coordinates. Each token then
     contains one patch of pixels in row-major order. *)
  let dims = Value.dims images in
  let batch = dims.:(0)
  and channels = dims.:(3) in
  let rows = dims.:(1) / size
  and cols = dims.:(2) / size in
  Value.reshape images ~dims:[: batch; rows; size; cols; size; channels :]
  |> Value.permute ~axes:[: 0; 1; 3; 2; 4; 5 :]
  |> Value.reshape ~dims:[: batch; rows * cols; size * size * channels :]
[@@requires height mod size = 0 && width mod size = 0]
;;

let%fox classify
  ~(patch_size : (int[@static]))
  ~(width : (int[@static]))
  ~(heads : (int[@static]))
  ~(classes : (int[@static]))
  ~(params : (Layers.params[@static]))
  (images : (Value.t[@shape [ batch; rows; columns; channels ]]))
  : (Value.t[@shape [ batch; classes ]])
  =
  let patches =
    (patchify ~size:patch_size [@fox]) images
    |> (Layers.linear ~seed:1 ~width params [@fox])
  in
  let batch = (Value.dims patches).:(0) in
  let cls =
    params ~seed:3 [: 1; 1; width :] |> Value.broadcast ~dims:[: batch; 1; width :]
  in
  let tokens
    : (Value.t[@shape [ batch; 1 + (rows / patch_size * (columns / patch_size)); width ]])
    =
    Value.concat [ cls; patches ] ~dim:1
  in
  let positions =
    params ~seed:4 [: 1; (Value.dims tokens).:(1); width :]
    |> Value.broadcast ~dims:(Value.dims tokens)
  in
  Value.add tokens positions
  |> (Layers.block ~seed:5 ~heads params [@fox])
  |> (Layers.norm ~params ~seed:31 [@fox])
  |> Value.slice ~dim:1 ~start:0 ~stop:1
  |> Value.reshape ~dims:[: batch; width :]
  |> (Layers.linear ~seed:33 ~width:classes params [@fox])
;;

let forward = classify ~patch_size:2 ~width:8 ~heads:2 ~classes:3

(* Red and green ramps with a blue diagonal, then the same image transposed. *)
let input =
  Tensor.init Float ~dims:[: 2; 4; 4; 3 :] ~f:(fun index ->
    let row, col =
      match index.:(0) with
      | 0 -> index.:(1), index.:(2)
      | _ -> index.:(2), index.:(1)
    in
    let ramp i = (Int.to_float i *. (2. /. 3.)) -. 1. in
    match index.:(3) with
    | 0 -> ramp col
    | 1 -> ramp row
    | _ -> if row = col then 1. else -1.)
  |> Value.of_tensor
;;

let example =
  { Model.summary =
      "Vision Transformer with square image patches and a learned class token"
  ; input
  ; forward = forward ~params:Layers.weight
  ; expected =
      (* Float64 PyTorch reference with a stride-two convolution for patch projection. *)
      Tensor.of_list2_exn
        Float
        [ [ -0.26770278862494384; 0.6700373202332554; 0.11336640807522774 ]
        ; [ -0.2674722828154515; 0.6310376714928425; 0.07436566155909852 ]
        ]
  }
;;

let textures ~seed =
  (* Each triplet shares the same RGB contrasts and phase, so the spatial pattern
     distinguishes the classes. Use fresh colors and pixel noise for validation. *)
  let rng = Splittable_random.of_int seed in
  let contrasts =
    Iarray.init 8 ~f:(fun _ ->
      Iarray.init 3 ~f:(fun _ -> Splittable_random.float rng ~lo:0.55 ~hi:0.95))
  in
  let count = Iarray.length contrasts * 3 in
  let label i = i % 3 in
  let images =
    Tensor.init Float32 ~dims:[: count; 4; 4; 3 :] ~f:(fun index ->
      let i = index.:(0) in
      let row = index.:(1) in
      let col = index.:(2) in
      let axis =
        match label i with
        | 0 -> row
        | 1 -> col
        | _ -> row + col
      in
      let group = i / 3 in
      let contrast = contrasts.:(group).:(index.:(3)) in
      let signal = if (axis + group) % 2 = 0 then -.contrast else contrast in
      Float32.of_float (signal +. Splittable_random.float rng ~lo:(-0.05) ~hi:0.05))
  in
  let labels =
    Tensor.init Int64 ~dims:[: count :] ~f:(fun i -> Int64.of_int (label i.:(0)))
  in
  ~inputs:(Value.of_tensor images), ~targets:(Training.labels ~classes:3 labels)
;;

let training =
  let batch = textures ~seed:20 in
  { Training.forward
  ; train = (fun _ -> batch)
  ; validation = textures ~seed:30
  ; steps = 70
  ; learning_rate = 0.01
  }
;;

let dataset () =
  let { Datasets.train_images; train_labels; test_images; test_labels } =
    Datasets.mnist ()
  in
  let pixels = Iarray.init 256 ~f:(fun i -> Float32.of_float (Int.to_float i /. 255.)) in
  let batch ~images ~labels ~count ~sample =
    let x =
      Tensor.init Float32 ~dims:[: count; 28; 28; 1 :] ~f:(fun i ->
        let offset = (((sample i.:(0) * 28) + i.:(1)) * 28) + i.:(2) in
        pixels.:(Char.to_int images.[offset]))
    in
    let y =
      Tensor.init Int64 ~dims:[: count :] ~f:(fun i ->
        Char.to_int labels.[sample i.:(0)] |> Int64.of_int)
    in
    ~inputs:(Value.of_tensor x), ~targets:(Training.labels ~classes:10 y)
  in
  (* One deterministic shuffle visits all 60,000 training images once. *)
  let count = 120 in
  let size = String.length train_labels in
  let order = Array.init size ~f:Fn.id in
  Array.permute order ~random_state:(Random.State.make [| 42 |]);
  let train step =
    batch ~images:train_images ~labels:train_labels ~count ~sample:(fun i ->
      order.(((step * count) + i) % size))
  in
  let forward = classify ~patch_size:7 ~width:32 ~heads:4 ~classes:10 in
  { Training.forward
  ; train
  ; validation =
      batch
        ~images:test_images
        ~labels:test_labels
        ~count:(String.length test_labels)
        ~sample:Fn.id
  ; steps = size / count
  ; learning_rate = 0.003
  }
;;

let%expect_test "patches and the RGB pixels within each patch are in row-major order" =
  let image =
    Tensor.Typed.arange 48
    |> Tensor.of_typed
    |> Tensor.reshape ~dims:[: 1; 4; 4; 3 :]
    |> Value.of_tensor
  in
  let patches =
    eval ~f:(fun () -> (patchify ~size:2 [@fox]) image) |> Value.to_tensor_exn
  in
  List.iter [ 0; 1; 2; 3 ] ~f:(fun i ->
    Tensor.left_slice patches ~indices:[: 0; i :] |> [%sexp_of: Tensor.t] |> print_s);
  [%expect
    {|
    (0 1 2 3 4 5 12 13 14 15 16 17)
    (6 7 8 9 10 11 18 19 20 21 22 23)
    (24 25 26 27 28 29 36 37 38 39 40 41)
    (30 31 32 33 34 35 42 43 44 45 46 47)
    |}]
;;

let%test_unit "classifying images together gives the same logits as separate calls" =
  let classify images =
    eval ~f:(fun () -> (example.forward [@fox]) images) |> Value.to_tensor_exn
  in
  let logits = classify input in
  List.iter [ 0; 1 ] ~f:(fun pos ->
    let one = Tensor.sub_left ~pos ~len:1 in
    let image = Value.to_tensor_exn input |> one |> Value.of_tensor in
    assert (Tensor.allclose (classify image) (one logits)))
;;

let%expect_test "patchify rejects partial patches on either axis" =
  let invalid ~height ~width =
    let image = Layers.weight ~seed:1 [: 1; height; width; 3 :] in
    Expect_test_helpers_core.require_does_raise (fun () ->
      eval ~f:(fun () -> (patchify ~size:2 [@fox]) image))
  in
  invalid ~height:5 ~width:4;
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function patchify" (
      "Fox requirement failed"
      (lhs (
        Mod
        (Var   height)
        (Const 2)))
      (relation Equal)
      (rhs (Const 0))
      (left  1)
      (right 0)))
    |}];
  invalid ~height:4 ~width:5;
  [%expect
    {|
    (src/exn.ml.Reraised "Fox function patchify" (
      "Fox requirement failed"
      (lhs (
        Mod
        (Var   width)
        (Const 2)))
      (relation Equal)
      (rhs (Const 0))
      (left  1)
      (right 0)))
    |}]
;;
